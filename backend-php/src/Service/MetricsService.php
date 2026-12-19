<?php

declare(strict_types=1);

namespace App\Service;

use App\Http\HttpException;

/**
 * Research results (reproduction and zero-day study) from artifacts/results.json,
 * written by the Python training pipeline.
 */
final class MetricsService
{
    public function __construct(private readonly string $resultsPath)
    {
    }

    /** @return array<string, mixed> */
    public function summary(): array
    {
        if (!is_file($this->resultsPath)) {
            throw new HttpException(503, 'Research results not found. Run python scripts/run_pipeline.py.');
        }
        $data = json_decode((string) file_get_contents($this->resultsPath), true);
        if (!is_array($data)) {
            throw new HttpException(500, 'results.json is not valid JSON.');
        }

        $zeroDay = is_array($data['zero_day'] ?? null) ? $data['zero_day'] : [];
        $protocol = is_array($zeroDay['protocol'] ?? null) ? $zeroDay['protocol'] : [];

        return [
            'paper' => $data['paper'] ?? null,
            'final_model' => $data['final_model'] ?? null,
            'models' => $data['metrics'] ?? [],
            'paper_comparison' => $data['paper_comparison'] ?? null,
            'dataset' => [
                'file' => $data['dataset']['file'] ?? null,
                'raw_rows' => $data['dataset']['raw_rows'] ?? null,
                'rows_after_cleaning' => $data['dataset']['rows_after_cleaning'] ?? null,
                'n_features' => $data['dataset']['n_features'] ?? null,
                'classes' => $data['dataset']['classes'] ?? [],
            ],
            'federated' => $data['federated'] ?? null,
            'detector' => $data['detector'] ?? null,
            'zero_day' => $zeroDay === [] ? null : [
                'seeds' => $zeroDay['seeds'] ?? [],
                'paper_protocol' => $protocol['artifact_present']['paper_protocol'] ?? null,
                'leak_free_protocol' => $protocol['artifact_fixed']['fair_protocol'] ?? null,
                'closed_set' => $zeroDay['closed_set'] ?? null,
                'detectors' => $zeroDay['per_detector'] ?? null,
            ],
            'build' => $data['build'] ?? null,
        ];
    }
}
