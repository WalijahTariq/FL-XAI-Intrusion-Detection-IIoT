<?php

declare(strict_types=1);

namespace App\Tests;

use App\Service\DetectionService;
use PHPUnit\Framework\TestCase;

final class DetectionRulesTest extends TestCase
{
    public function testCorrectWhenLabelMatches(): void
    {
        $this->assertTrue(DetectionService::isCorrect('DDoS_UDP', 'attack', 'DDoS_UDP'));
        $this->assertFalse(DetectionService::isCorrect('DDoS_UDP', 'attack', 'XSS'));
    }

    public function testUnknownCountsAsCaughtOnlyForAttacks(): void
    {
        $this->assertTrue(DetectionService::isCorrect('DDoS_UDP', 'unknown', 'Unknown attack'));
        $this->assertFalse(DetectionService::isCorrect('Normal', 'unknown', 'Unknown attack'));
    }

    public function testNoTrueLabelGivesNull(): void
    {
        $this->assertNull(DetectionService::isCorrect(null, 'normal', 'Normal'));
    }
}
