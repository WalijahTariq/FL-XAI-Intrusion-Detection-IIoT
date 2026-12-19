<?php

declare(strict_types=1);

namespace App\Service;

use App\Http\HttpException;

/** MlClientInterface over HTTP (curl). */
final class HttpMlClient implements MlClientInterface
{
    /** @var list<array<string, mixed>>|null samples change only when the model is retrained */
    private ?array $samplesCache = null;

    public function __construct(private readonly string $baseUrl, private readonly int $timeout = 15)
    {
    }

    public function health(): array
    {
        return $this->request('GET', '/api/health');
    }

    public function model(): array
    {
        return $this->request('GET', '/api/model');
    }

    public function samples(): array
    {
        if ($this->samplesCache === null) {
            $data = $this->request('GET', '/api/samples');
            $samples = $data['samples'] ?? [];
            /** @var list<array<string, mixed>> $list */
            $list = is_array($samples) ? array_values($samples) : [];
            $this->samplesCache = $list;
        }

        return $this->samplesCache;
    }

    public function detect(array $record, string $model): array
    {
        $data = $this->request('POST', '/api/detect', ['record' => $record, 'model' => $model]);
        $results = $data['results'] ?? null;
        if (!is_array($results) || !isset($results[0]) || !is_array($results[0])) {
            throw new HttpException(502, 'ML service returned an unexpected answer.');
        }

        /** @var array<string, mixed> */
        return $results[0];
    }

    /**
     * @param array<string, mixed>|null $body
     *
     * @return array<string, mixed>
     */
    private function request(string $method, string $path, ?array $body = null): array
    {
        $ch = curl_init($this->baseUrl . $path);
        curl_setopt_array($ch, [
            CURLOPT_RETURNTRANSFER => true,
            CURLOPT_CUSTOMREQUEST => $method,
            CURLOPT_TIMEOUT => $this->timeout,
            CURLOPT_CONNECTTIMEOUT => 3,
            CURLOPT_HTTPHEADER => ['Content-Type: application/json', 'Accept: application/json'],
        ]);
        if ($body !== null) {
            curl_setopt($ch, CURLOPT_POSTFIELDS, (string) json_encode($body));
        }
        $raw = curl_exec($ch);
        $status = (int) curl_getinfo($ch, CURLINFO_HTTP_CODE);
        $error = curl_error($ch);
        curl_close($ch);

        if (!is_string($raw)) {
            throw new HttpException(503, 'ML service unreachable: ' . $error);
        }
        $data = json_decode($raw, true);
        if (!is_array($data)) {
            throw new HttpException(502, 'ML service returned invalid JSON (HTTP ' . $status . ').');
        }
        if ($status >= 400) {
            $message = is_string($data['error'] ?? null) ? $data['error'] : 'HTTP ' . $status;
            throw new HttpException($status === 503 ? 503 : 502, 'ML service error: ' . $message);
        }

        /** @var array<string, mixed> $data */
        return $data;
    }
}
