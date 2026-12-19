<?php

declare(strict_types=1);

namespace App;

use App\Http\HttpException;
use App\Http\Request;
use App\Http\Response;
use App\Http\Router;
use App\Service\AuthService;
use App\Service\CatalogService;
use App\Service\Database;
use App\Service\DetectionService;
use App\Service\MetricsService;
use App\Service\MlClientInterface;

/**
 * The REST API. Routes:
 *
 *   GET  /api/health                 PHP, database and ML service status
 *   POST /api/auth/register          {name, email, password}  -> {user, token}
 *   POST /api/auth/login             {email, password}        -> {user, token}
 *   GET  /api/auth/me                (login)                  -> {user}
 *   POST /api/auth/logout            (login)
 *   GET  /api/catalog                traffic classes (Normal + 12 attacks)
 *   GET  /api/catalog/{id}           one class with its example records
 *   GET  /api/samples                all example records (id, label, name)
 *   GET  /api/samples/{id}           one example record with all 45 values
 *   GET  /api/model                  detector models, thresholds and test scores
 *   GET  /api/metrics                research results (reproduction + zero-day study)
 *   POST /api/detections             (login) {record | sample_id, model} -> saved result
 *   GET  /api/detections             (login) the user's results
 *   GET  /api/detections/{id}        (login) one result with ranking and input
 */
final class App
{
    private Router $router;
    private AuthService $auth;
    private CatalogService $catalog;
    private DetectionService $detections;
    private MetricsService $metrics;

    public function __construct(
        private readonly Config $config,
        private readonly Database $db,
        private readonly MlClientInterface $ml,
    ) {
        $this->auth = new AuthService($db, $config->tokenTtlSeconds);
        $this->catalog = new CatalogService($ml);
        $this->detections = new DetectionService($db, $ml, $this->catalog);
        $this->metrics = new MetricsService($config->resultsPath);
        $this->router = new Router();
        $this->routes();
    }

    public function handle(Request $request): Response
    {
        $origin = $request->header('Origin');
        if ($request->method === 'OPTIONS') {
            $response = new Response(204);
        } else {
            try {
                $response = $this->router->dispatch($request);
            } catch (HttpException $e) {
                $response = Response::error($e->status, $e->getMessage());
            } catch (\Throwable $e) {
                error_log('Unhandled error: ' . $e);
                $response = Response::error(500, 'Internal server error.');
            }
        }

        return $this->withCors($response, $origin);
    }

    private function withCors(Response $response, ?string $origin): Response
    {
        $response->headers['Vary'] = 'Origin';
        if ($origin !== null && in_array($origin, $this->config->corsOrigins, true)) {
            $response->headers['Access-Control-Allow-Origin'] = $origin;
            $response->headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS';
            $response->headers['Access-Control-Allow-Headers'] = 'Content-Type, Authorization';
            $response->headers['Access-Control-Max-Age'] = '600';
        }

        return $response;
    }

    private function routes(): void
    {
        $r = $this->router;

        $r->add('GET', '/', fn (): Response => Response::json([
            'message' => 'FL-XAI IIoT intrusion detection API (PHP)',
            'version' => $this->config->appVersion,
            'docs' => 'See README.md, section 2, for the list of endpoints.',
        ]));

        $r->add('GET', '/api/health', function (): Response {
            $ml = 'ok';
            try {
                $this->ml->health();
            } catch (HttpException $e) {
                $ml = 'down: ' . $e->getMessage();
            }
            $ok = $this->db->ping() && $ml === 'ok';

            return Response::json([
                'status' => $ok ? 'ok' : 'degraded',
                'service' => 'backend-php',
                'version' => $this->config->appVersion,
                'php' => PHP_VERSION,
                'database' => 'ok',
                'ml_service' => $ml,
            ], $ok ? 200 : 503);
        });

        $r->add('POST', '/api/auth/register', function (Request $req): Response {
            $body = $req->json();

            return Response::json($this->auth->register(
                self::str($body, 'name'),
                self::str($body, 'email'),
                self::str($body, 'password'),
            ), 201);
        });

        $r->add('POST', '/api/auth/login', function (Request $req): Response {
            $body = $req->json();

            return Response::json($this->auth->login(self::str($body, 'email'), self::str($body, 'password')));
        });

        $r->add('GET', '/api/auth/me', fn (Request $req): Response => Response::json([
            'user' => $this->auth->userFromToken($req->bearerToken()),
        ]));

        $r->add('POST', '/api/auth/logout', function (Request $req): Response {
            $this->auth->userFromToken($req->bearerToken());
            $this->auth->logout((string) $req->bearerToken());

            return Response::json(['status' => 'ok']);
        });

        $r->add('GET', '/api/catalog', fn (): Response => Response::json(['classes' => $this->catalog->list()]));
        $r->add('GET', '/api/catalog/{id}', fn (Request $req): Response => Response::json($this->catalog->get($req->param('id'))));
        $r->add('GET', '/api/samples', fn (): Response => Response::json(['samples' => $this->catalog->samples()]));
        $r->add('GET', '/api/samples/{id}', function (Request $req): Response {
            if (!ctype_digit($req->param('id'))) {
                throw new HttpException(404, 'Example record not found.');
            }

            return Response::json($this->catalog->sample((int) $req->param('id')));
        });

        $r->add('GET', '/api/model', fn (): Response => Response::json($this->ml->model()));
        $r->add('GET', '/api/metrics', fn (): Response => Response::json($this->metrics->summary()));

        $r->add('POST', '/api/detections', function (Request $req): Response {
            $user = $this->auth->userFromToken($req->bearerToken());

            return Response::json(['result' => $this->detections->submit($user, $req->json())], 201);
        });
        $r->add('GET', '/api/detections', function (Request $req): Response {
            $user = $this->auth->userFromToken($req->bearerToken());

            return Response::json(['results' => $this->detections->list($user)]);
        });
        $r->add('GET', '/api/detections/{id}', function (Request $req): Response {
            $user = $this->auth->userFromToken($req->bearerToken());
            if (!ctype_digit($req->param('id'))) {
                throw new HttpException(404, 'Result not found.');
            }

            return Response::json(['result' => $this->detections->get($user, (int) $req->param('id'))]);
        });
    }

    /** @param array<string, mixed> $body */
    private static function str(array $body, string $key): string
    {
        $value = $body[$key] ?? '';
        if (!is_string($value)) {
            throw new HttpException(422, '"' . $key . '" must be text.');
        }

        return $value;
    }
}
