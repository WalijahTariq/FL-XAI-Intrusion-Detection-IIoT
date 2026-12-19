<?php

declare(strict_types=1);

namespace App\Tests;

use App\App;
use App\Config;
use App\Http\Request;
use App\Http\Response;
use App\Service\Database;
use PHPUnit\Framework\TestCase;

/** The whole API with an in-memory database and a fake ML service. */
final class ApiTest extends TestCase
{
    private App $app;
    private FakeMlClient $ml;
    private string $resultsFile;

    protected function setUp(): void
    {
        $this->resultsFile = (string) tempnam(sys_get_temp_dir(), 'results');
        file_put_contents($this->resultsFile, (string) json_encode([
            'final_model' => 'Hybrid XGB-LGBM (calibrated)',
            'metrics' => [['model' => 'XGBoost', 'accuracy' => 0.945]],
            'dataset' => ['rows_after_cleaning' => 155585],
        ]));
        $config = new Config(':memory:', 'http://ml', $this->resultsFile, ['http://localhost:3000'], 3600, 'test');
        $this->ml = new FakeMlClient();
        $this->app = new App($config, new Database(':memory:'), $this->ml);
    }

    protected function tearDown(): void
    {
        @unlink($this->resultsFile);
    }

    /** @param array<string, mixed>|null $body */
    private function call(string $method, string $path, ?array $body = null, ?string $token = null, ?string $origin = null): Response
    {
        $headers = [];
        if ($token !== null) {
            $headers['Authorization'] = 'Bearer ' . $token;
        }
        if ($origin !== null) {
            $headers['Origin'] = $origin;
        }

        return $this->app->handle(new Request($method, $path, $headers, $body === null ? '' : (string) json_encode($body)));
    }

    private function registerAndGetToken(string $email = 'walijah@example.com'): string
    {
        $res = $this->call('POST', '/api/auth/register', ['name' => 'Walijah', 'email' => $email, 'password' => 'secret123']);
        $this->assertSame(201, $res->status, $res->body);

        return (string) $res->data()['token'];
    }

    public function testHealthReportsDatabaseAndMlService(): void
    {
        $res = $this->call('GET', '/api/health');
        $this->assertSame(200, $res->status);
        $this->assertSame('ok', $res->data()['ml_service']);

        $this->ml->down = true;
        $res = $this->call('GET', '/api/health');
        $this->assertSame(503, $res->status);
        $this->assertSame('degraded', $res->data()['status']);
    }

    public function testRegisterLoginMeLogout(): void
    {
        $token = $this->registerAndGetToken();
        $this->assertSame(64, strlen($token));

        $this->assertSame(409, $this->call('POST', '/api/auth/register',
            ['name' => 'X', 'email' => 'WALIJAH@example.com', 'password' => 'secret123'])->status);
        $this->assertSame(401, $this->call('POST', '/api/auth/login',
            ['email' => 'walijah@example.com', 'password' => 'wrong-pass'])->status);

        $login = $this->call('POST', '/api/auth/login', ['email' => 'walijah@example.com', 'password' => 'secret123']);
        $this->assertSame(200, $login->status);
        $token2 = (string) $login->data()['token'];

        $me = $this->call('GET', '/api/auth/me', null, $token2);
        $this->assertSame('Walijah', $me->data()['user']['name']);
        $this->assertArrayNotHasKey('password_hash', $me->data()['user']);

        $this->assertSame(200, $this->call('POST', '/api/auth/logout', null, $token2)->status);
        $this->assertSame(401, $this->call('GET', '/api/auth/me', null, $token2)->status);
    }

    public function testRegistrationValidation(): void
    {
        $this->assertSame(422, $this->call('POST', '/api/auth/register', ['name' => '', 'email' => 'a@b.co', 'password' => 'secret123'])->status);
        $this->assertSame(422, $this->call('POST', '/api/auth/register', ['name' => 'A', 'email' => 'not-an-email', 'password' => 'secret123'])->status);
        $this->assertSame(422, $this->call('POST', '/api/auth/register', ['name' => 'A', 'email' => 'a@b.co', 'password' => 'short'])->status);
        $bad = $this->app->handle(new Request('POST', '/api/auth/register', [], '[1,2]'));
        $this->assertSame(400, $bad->status);
    }

    public function testCatalogListDetailsAndSample(): void
    {
        $list = $this->call('GET', '/api/catalog')->data()['classes'];
        $this->assertCount(13, $list);
        $ids = array_column($list, 'id');
        $this->assertContains('DDoS_UDP', $ids);

        $detail = $this->call('GET', '/api/catalog/DDoS_UDP');
        $this->assertSame(200, $detail->status);
        $this->assertSame('DDoS', $detail->data()['category']);
        $this->assertSame(1, $detail->data()['examples'][0]['id']);

        $this->assertSame(404, $this->call('GET', '/api/catalog/Nope')->status);
        $all = $this->call('GET', '/api/samples')->data()['samples'];
        $this->assertCount(2, $all);
        $this->assertArrayNotHasKey('values', $all[0]);
        $sample = $this->call('GET', '/api/samples/1')->data();
        $this->assertSame('DDoS_UDP', $sample['label']);
        $this->assertSame(404, $this->call('GET', '/api/samples/999')->status);
    }

    public function testDetectionNeedsLoginAndIsSavedPerUser(): void
    {
        $this->assertSame(401, $this->call('POST', '/api/detections', ['sample_id' => 1])->status);

        $token = $this->registerAndGetToken();
        $res = $this->call('POST', '/api/detections', ['sample_id' => 1], $token);
        $this->assertSame(201, $res->status, $res->body);
        $result = $res->data()['result'];
        $this->assertSame('DDoS_UDP', $result['label']);
        $this->assertSame('DDoS_UDP', $result['true_label']);
        $this->assertTrue($result['correct']);

        $typed = $this->call('POST', '/api/detections', ['record' => ['tcp.flags' => 16], 'model' => 'main'], $token);
        $this->assertSame('Normal', $typed->data()['result']['label']);
        $this->assertNull($typed->data()['result']['correct']);

        $demo = $this->call('POST', '/api/detections', ['sample_id' => 1, 'model' => 'zero_day_demo'], $token);
        $this->assertSame('unknown', $demo->data()['result']['kind']);

        $history = $this->call('GET', '/api/detections', null, $token)->data()['results'];
        $this->assertCount(3, $history);
        $this->assertSame('zero_day_demo', $history[0]['model']);    // newest first

        $one = $this->call('GET', '/api/detections/' . $result['id'], null, $token)->data()['result'];
        $this->assertSame(0, $one['record']['tcp.flags']);
        $this->assertSame('DDoS_UDP', $one['ranking'][0]['cls']);

        $other = $this->registerAndGetToken('someone@example.com');
        $this->assertSame(404, $this->call('GET', '/api/detections/' . $result['id'], null, $other)->status);
        $this->assertCount(0, $this->call('GET', '/api/detections', null, $other)->data()['results']);
    }

    public function testDetectionInputValidation(): void
    {
        $token = $this->registerAndGetToken();
        $this->assertSame(422, $this->call('POST', '/api/detections', [], $token)->status);
        $this->assertSame(422, $this->call('POST', '/api/detections', ['record' => ['a' => ['nested']]], $token)->status);
        $this->assertSame(422, $this->call('POST', '/api/detections', ['sample_id' => 1, 'model' => 'bad'], $token)->status);
        $this->assertSame(404, $this->call('POST', '/api/detections', ['sample_id' => 999], $token)->status);
        $this->assertSame([], $this->ml->calls);
    }

    public function testMlServiceDownGives503(): void
    {
        $token = $this->registerAndGetToken();
        $this->ml->down = true;
        $this->assertSame(503, $this->call('POST', '/api/detections', ['record' => ['tcp.flags' => 0]], $token)->status);
    }

    public function testCorsOnlyForAllowedOrigin(): void
    {
        $ok = $this->call('OPTIONS', '/api/detections', null, null, 'http://localhost:3000');
        $this->assertSame(204, $ok->status);
        $this->assertSame('http://localhost:3000', $ok->headers['Access-Control-Allow-Origin']);
        $this->assertStringContainsString('Authorization', $ok->headers['Access-Control-Allow-Headers']);

        $evil = $this->call('GET', '/api/catalog', null, null, 'http://evil.example');
        $this->assertArrayNotHasKey('Access-Control-Allow-Origin', $evil->headers);
    }

    public function testMetricsFromResultsFile(): void
    {
        $res = $this->call('GET', '/api/metrics');
        $this->assertSame(200, $res->status);
        $this->assertSame('Hybrid XGB-LGBM (calibrated)', $res->data()['final_model']);
        $this->assertSame(155585, $res->data()['dataset']['rows_after_cleaning']);
    }
}
