<?php

declare(strict_types=1);

namespace App\Tests;

use App\Http\HttpException;
use App\Service\MlClientInterface;

/** Stand-in for the Python ML service, so the PHP tests need no network. */
final class FakeMlClient implements MlClientInterface
{
    public bool $down = false;
    /** @var list<array<string, mixed>> */
    public array $calls = [];

    public function health(): array
    {
        if ($this->down) {
            throw new HttpException(503, 'ML service unreachable');
        }

        return ['status' => 'ok'];
    }

    public function model(): array
    {
        return ['models' => ['main' => ['threshold' => 0.45], 'zero_day_demo' => ['threshold' => 0.4]]];
    }

    public function samples(): array
    {
        return [
            ['id' => 0, 'label' => 'Normal', 'name' => 'Normal #1', 'values' => ['tcp.flags' => 16, 'mqtt.protoname' => 'MQTT']],
            ['id' => 1, 'label' => 'DDoS_UDP', 'name' => 'DDoS_UDP #1', 'values' => ['tcp.flags' => 0, 'mqtt.protoname' => '0.0']],
        ];
    }

    public function detect(array $record, string $model): array
    {
        if ($this->down) {
            throw new HttpException(503, 'ML service unreachable');
        }
        $this->calls[] = ['record' => $record, 'model' => $model];
        $attack = ($record['tcp.flags'] ?? 1) === 0;
        if ($model === 'zero_day_demo' && $attack) {
            return ['kind' => 'unknown', 'label' => 'Unknown attack', 'predicted_class' => 'Zero_Day',
                'confidence' => 0.31, 'threshold' => 0.4, 'ranking' => [['cls' => 'Zero_Day', 'p' => 0.31]]];
        }

        return $attack
            ? ['kind' => 'attack', 'label' => 'DDoS_UDP', 'predicted_class' => 'DDoS_UDP', 'confidence' => 0.99,
                'threshold' => 0.45, 'ranking' => [['cls' => 'DDoS_UDP', 'p' => 0.99]]]
            : ['kind' => 'normal', 'label' => 'Normal', 'predicted_class' => 'Normal', 'confidence' => 0.97,
                'threshold' => 0.45, 'ranking' => [['cls' => 'Normal', 'p' => 0.97]]];
    }
}
