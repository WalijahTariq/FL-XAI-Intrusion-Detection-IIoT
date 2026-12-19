<?php

declare(strict_types=1);

namespace App\Service;

use App\Http\HttpException;

/**
 * Catalog of the 13 traffic classes the detector knows (Normal + 12 attacks),
 * with a short description, and the real example records from the test set.
 */
final class CatalogService
{
    /** @var array<string, array{name: string, category: string, protocol: string, description: string}> */
    public const CLASSES = [
        'Normal' => ['name' => 'Normal traffic', 'category' => 'Benign', 'protocol' => 'Mixed',
            'description' => 'Regular traffic between IIoT sensors, actuators and gateways (MQTT, Modbus/TCP, HTTP, DNS).'],
        'Backdoor' => ['name' => 'Backdoor', 'category' => 'Malware', 'protocol' => 'TCP',
            'description' => 'Hidden remote access to a device that bypasses normal authentication.'],
        'DDoS_HTTP' => ['name' => 'DDoS HTTP flood', 'category' => 'DDoS', 'protocol' => 'HTTP',
            'description' => 'Many HTTP requests from several sources that exhaust a web service.'],
        'DDoS_ICMP' => ['name' => 'DDoS ICMP flood', 'category' => 'DDoS', 'protocol' => 'ICMP',
            'description' => 'A flood of ping (ICMP echo) packets that saturates the network.'],
        'DDoS_TCP' => ['name' => 'DDoS TCP SYN flood', 'category' => 'DDoS', 'protocol' => 'TCP',
            'description' => 'Many half-open TCP connections that exhaust the target\'s connection table.'],
        'DDoS_UDP' => ['name' => 'DDoS UDP flood', 'category' => 'DDoS', 'protocol' => 'UDP',
            'description' => 'High-volume UDP packets sent to random ports to overload the target.'],
        'Password' => ['name' => 'Password attack', 'category' => 'Injection / access', 'protocol' => 'HTTP',
            'description' => 'Brute-force or dictionary attempts to guess login credentials.'],
        'Port_Scanning' => ['name' => 'Port scanning', 'category' => 'Information gathering', 'protocol' => 'TCP',
            'description' => 'Probing many ports to find open services before an attack.'],
        'SQL_injection' => ['name' => 'SQL injection', 'category' => 'Injection', 'protocol' => 'HTTP',
            'description' => 'Malicious SQL in request parameters to read or change a database.'],
        'Uploading' => ['name' => 'Malicious uploading', 'category' => 'Injection', 'protocol' => 'HTTP',
            'description' => 'Uploading a malicious file (e.g. a web shell) to a server.'],
        'Vulnerability_scanner' => ['name' => 'Vulnerability scanning', 'category' => 'Information gathering', 'protocol' => 'TCP/HTTP',
            'description' => 'Automated tools probing services for known weaknesses.'],
        'XSS' => ['name' => 'Cross-site scripting', 'category' => 'Injection', 'protocol' => 'HTTP',
            'description' => 'Injecting scripts into web pages that other users then run.'],
        'Zero_Day' => ['name' => 'Ransomware ("Zero_Day" in the paper)', 'category' => 'Malware', 'protocol' => 'Mixed',
            'description' => 'Ransomware traffic, relabelled "Zero_Day" by the original paper. It is in the training data, so it is not a true zero-day attack.'],
    ];

    public function __construct(private readonly MlClientInterface $ml)
    {
    }

    /**
     * All classes with the number of example records.
     *
     * @return list<array<string, mixed>>
     */
    public function list(): array
    {
        $counts = [];
        foreach ($this->ml->samples() as $s) {
            $label = (string) ($s['label'] ?? '');
            $counts[$label] = ($counts[$label] ?? 0) + 1;
        }
        $out = [];
        foreach (self::CLASSES as $id => $info) {
            $out[] = ['id' => $id] + $info + ['examples' => $counts[$id] ?? 0];
        }

        return $out;
    }

    /**
     * One class with its example records (without the 45 values, to keep it small).
     *
     * @return array<string, mixed>
     */
    public function get(string $id): array
    {
        if (!isset(self::CLASSES[$id])) {
            throw new HttpException(404, 'Unknown traffic class: ' . $id);
        }
        $examples = [];
        foreach ($this->ml->samples() as $s) {
            if (($s['label'] ?? null) === $id) {
                $examples[] = ['id' => $s['id'] ?? null, 'name' => $s['name'] ?? null, 'label' => $id];
            }
        }

        return ['id' => $id] + self::CLASSES[$id] + ['examples' => $examples];
    }

    /**
     * All example records without their values (for pickers).
     *
     * @return list<array<string, mixed>>
     */
    public function samples(): array
    {
        return array_map(
            static fn (array $s): array => ['id' => $s['id'] ?? null, 'label' => $s['label'] ?? null, 'name' => $s['name'] ?? null],
            $this->ml->samples(),
        );
    }

    /**
     * One example record with all its values.
     *
     * @return array<string, mixed>
     */
    public function sample(int $id): array
    {
        foreach ($this->ml->samples() as $s) {
            if ((int) ($s['id'] ?? -1) === $id) {
                return $s;
            }
        }
        throw new HttpException(404, 'Example record not found: ' . $id);
    }
}
