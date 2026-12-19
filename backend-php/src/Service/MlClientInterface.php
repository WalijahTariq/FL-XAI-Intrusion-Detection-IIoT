<?php

declare(strict_types=1);

namespace App\Service;

/**
 * The Python ML inference service (ml-service/app.py), reached over the Docker network.
 */
interface MlClientInterface
{
    /** @return array<string, mixed> health answer of the ML service */
    public function health(): array;

    /** @return array<string, mixed> models, classes, thresholds, test scores */
    public function model(): array;

    /** @return list<array<string, mixed>> example records (id, label, name, values) */
    public function samples(): array;

    /**
     * Classify one traffic record.
     *
     * @param array<string, mixed> $record column name => value
     *
     * @return array<string, mixed> kind, label, predicted_class, confidence, threshold, ranking
     */
    public function detect(array $record, string $model): array;
}
