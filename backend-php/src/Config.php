<?php

declare(strict_types=1);

namespace App;

/**
 * Runtime settings, read from environment variables (set in .env / compose.yaml).
 */
final class Config
{
    /**
     * @param list<string> $corsOrigins
     */
    public function __construct(
        public readonly string $databasePath,
        public readonly string $mlServiceUrl,
        public readonly string $resultsPath,
        public readonly array $corsOrigins,
        public readonly int $tokenTtlSeconds,
        public readonly string $appVersion,
    ) {
    }

    public static function fromEnv(): self
    {
        $env = static fn (string $name, string $default): string => (string) (getenv($name) ?: $default);
        $origins = array_values(array_filter(array_map('trim', explode(',', $env('CORS_ORIGINS', 'http://localhost:3000')))));

        return new self(
            databasePath: $env('DB_PATH', __DIR__ . '/../data/app.sqlite'),
            mlServiceUrl: rtrim($env('ML_SERVICE_URL', 'http://localhost:5000'), '/'),
            resultsPath: $env('RESULTS_PATH', __DIR__ . '/../../artifacts/results.json'),
            corsOrigins: $origins,
            tokenTtlSeconds: (int) $env('TOKEN_TTL_SECONDS', '86400'),
            appVersion: $env('APP_VERSION', 'dev'),
        );
    }
}
