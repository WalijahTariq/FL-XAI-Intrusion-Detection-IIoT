<?php

declare(strict_types=1);

namespace App\Service;

use App\Http\HttpException;

/**
 * Detection requests ("result submissions"): validates the input, asks the ML
 * service, saves the answer for the user, and lists past results.
 */
final class DetectionService
{
    public const MODELS = ['main', 'zero_day_demo'];
    private const MAX_FIELDS = 200;

    public function __construct(
        private readonly Database $db,
        private readonly MlClientInterface $ml,
        private readonly CatalogService $catalog,
    ) {
    }

    /**
     * @param array<string, mixed> $user
     * @param array<string, mixed> $input {record?: object, sample_id?: int, model?: string}
     *
     * @return array<string, mixed> the saved result
     */
    public function submit(array $user, array $input): array
    {
        $model = is_string($input['model'] ?? null) ? $input['model'] : 'main';
        if (!in_array($model, self::MODELS, true)) {
            throw new HttpException(422, 'model must be one of: ' . implode(', ', self::MODELS));
        }

        $sampleId = null;
        $trueLabel = null;
        if (isset($input['sample_id'])) {
            if (!is_int($input['sample_id']) && !ctype_digit((string) $input['sample_id'])) {
                throw new HttpException(422, 'sample_id must be a number.');
            }
            $sample = $this->catalog->sample((int) $input['sample_id']);
            $sampleId = (int) $input['sample_id'];
            $trueLabel = is_string($sample['label'] ?? null) ? $sample['label'] : null;
            $record = is_array($sample['values'] ?? null) ? $sample['values'] : [];
        } elseif (isset($input['record']) && is_array($input['record']) && !array_is_list($input['record'])) {
            $record = $input['record'];
        } else {
            throw new HttpException(422, 'Send "record" (column name -> value) or "sample_id".');
        }
        if (count($record) > self::MAX_FIELDS) {
            throw new HttpException(422, 'Too many fields in record.');
        }
        foreach ($record as $key => $value) {
            if (!is_string($key) || !(is_scalar($value) || $value === null)) {
                throw new HttpException(422, 'Record values must be numbers or text.');
            }
        }

        $answer = $this->ml->detect($record, $model);
        foreach (['kind', 'label', 'predicted_class', 'confidence', 'threshold', 'ranking'] as $key) {
            if (!array_key_exists($key, $answer)) {
                throw new HttpException(502, 'ML service answer is missing "' . $key . '".');
            }
        }

        $stmt = $this->db->pdo->prepare(
            'INSERT INTO detections (user_id, model, sample_id, true_label, kind, label, predicted_class,
                confidence, threshold, ranking_json, record_json, created_at)
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)'
        );
        $stmt->execute([
            (int) $user['id'], $model, $sampleId, $trueLabel,
            (string) $answer['kind'], (string) $answer['label'], (string) $answer['predicted_class'],
            (float) $answer['confidence'], (float) $answer['threshold'],
            (string) json_encode($answer['ranking']), (string) json_encode($record), gmdate('c'),
        ]);

        return $this->get($user, (int) $this->db->pdo->lastInsertId());
    }

    /**
     * The user's results, newest first.
     *
     * @param array<string, mixed> $user
     *
     * @return list<array<string, mixed>>
     */
    public function list(array $user, int $limit = 50): array
    {
        $stmt = $this->db->pdo->prepare(
            'SELECT id, model, sample_id, true_label, kind, label, predicted_class, confidence, threshold, created_at
             FROM detections WHERE user_id = ? ORDER BY id DESC LIMIT ?'
        );
        $stmt->bindValue(1, (int) $user['id'], \PDO::PARAM_INT);
        $stmt->bindValue(2, max(1, min($limit, 500)), \PDO::PARAM_INT);
        $stmt->execute();

        return array_map(fn (array $r): array => $this->shape($r), $stmt->fetchAll());
    }

    /**
     * One result with the full ranking and the input record. Only the owner may see it.
     *
     * @param array<string, mixed> $user
     *
     * @return array<string, mixed>
     */
    public function get(array $user, int $id): array
    {
        $stmt = $this->db->pdo->prepare('SELECT * FROM detections WHERE id = ? AND user_id = ?');
        $stmt->execute([$id, (int) $user['id']]);
        $row = $stmt->fetch();
        if (!is_array($row)) {
            throw new HttpException(404, 'Result not found.');
        }
        $out = $this->shape($row);
        $out['ranking'] = json_decode((string) $row['ranking_json'], true);
        $out['record'] = json_decode((string) $row['record_json'], true);

        return $out;
    }

    /**
     * @param array<string, mixed> $r
     *
     * @return array<string, mixed>
     */
    private function shape(array $r): array
    {
        return [
            'id' => (int) $r['id'],
            'model' => $r['model'],
            'sample_id' => $r['sample_id'] === null ? null : (int) $r['sample_id'],
            'true_label' => $r['true_label'],
            'kind' => $r['kind'],
            'label' => $r['label'],
            'predicted_class' => $r['predicted_class'],
            'confidence' => (float) $r['confidence'],
            'threshold' => (float) $r['threshold'],
            'correct' => self::isCorrect($r['true_label'], (string) $r['kind'], (string) $r['label']),
            'created_at' => $r['created_at'],
        ];
    }

    /** Was the answer right? null when the true label is unknown (hand-typed record). */
    public static function isCorrect(mixed $trueLabel, string $kind, string $label): ?bool
    {
        if (!is_string($trueLabel) || $trueLabel === '') {
            return null;
        }
        if ($kind === 'unknown') {
            return $trueLabel !== 'Normal'; // an attack sent for review counts as caught
        }

        return $label === $trueLabel;
    }
}
