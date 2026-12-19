<?php

declare(strict_types=1);

namespace App\Tests;

use App\Http\Request;
use App\Http\Response;
use App\Http\Router;
use PHPUnit\Framework\TestCase;

final class RouterTest extends TestCase
{
    public function testRouteParametersAreExtracted(): void
    {
        $router = new Router();
        $router->add('GET', '/api/catalog/{id}', fn (Request $r): Response => Response::json(['id' => $r->param('id')]));

        $res = $router->dispatch(new Request('GET', '/api/catalog/DDoS_UDP'));

        $this->assertSame(200, $res->status);
        $this->assertSame(['id' => 'DDoS_UDP'], $res->data());
    }

    public function testUnknownPathIs404AndWrongMethodIs405(): void
    {
        $router = new Router();
        $router->add('GET', '/api/health', fn (): Response => Response::json([]));

        $this->assertSame(404, $router->dispatch(new Request('GET', '/nope'))->status);
        $this->assertSame(405, $router->dispatch(new Request('POST', '/api/health'))->status);
    }

    public function testTrailingSlashIsIgnored(): void
    {
        $router = new Router();
        $router->add('GET', '/api/health', fn (): Response => Response::json(['ok' => true]));

        $this->assertSame(200, $router->dispatch(new Request('GET', '/api/health/'))->status);
    }

    public function testBearerTokenAndJsonBody(): void
    {
        $req = new Request('POST', '/x', ['authorization' => 'Bearer abc123'], '{"a": 1}');

        $this->assertSame('abc123', $req->bearerToken());
        $this->assertSame(['a' => 1], $req->json());
    }
}
