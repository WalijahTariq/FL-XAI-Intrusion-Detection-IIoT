<?php

declare(strict_types=1);

namespace App\Http;

/**
 * An HTTP request, independent of PHP's superglobals so the API can be tested.
 */
final class Request
{
    /** @var array<string, string> */
    private array $headers;

    /** @var array<string, string> route parameters filled in by the router */
    private array $params = [];

    /**
     * @param array<string, string> $headers header names in any case
     * @param array<string, mixed>  $query
     */
    public function __construct(
        public readonly string $method,
        public readonly string $path,
        array $headers = [],
        public readonly string $body = '',
        public readonly array $query = [],
    ) {
        $this->headers = [];
        foreach ($headers as $name => $value) {
            $this->headers[strtolower($name)] = $value;
        }
    }

    public static function fromGlobals(): self
    {
        $headers = [];
        if (function_exists('getallheaders')) {
            foreach ((array) getallheaders() as $name => $value) {
                $headers[(string) $name] = (string) $value;
            }
        }
        foreach ($_SERVER as $key => $value) {
            if (is_string($value) && str_starts_with((string) $key, 'HTTP_')) {
                $headers[str_replace('_', '-', substr((string) $key, 5))] = $value;
            }
        }
        if (isset($_SERVER['REDIRECT_HTTP_AUTHORIZATION']) && is_string($_SERVER['REDIRECT_HTTP_AUTHORIZATION'])) {
            $headers['Authorization'] = $_SERVER['REDIRECT_HTTP_AUTHORIZATION'];
        }
        $uri = is_string($_SERVER['REQUEST_URI'] ?? null) ? $_SERVER['REQUEST_URI'] : '/';
        $path = parse_url($uri, PHP_URL_PATH);
        $method = is_string($_SERVER['REQUEST_METHOD'] ?? null) ? $_SERVER['REQUEST_METHOD'] : 'GET';
        $body = file_get_contents('php://input');

        return new self(
            strtoupper($method),
            is_string($path) ? $path : '/',
            $headers,
            $body === false ? '' : $body,
            $_GET,
        );
    }

    public function header(string $name): ?string
    {
        return $this->headers[strtolower($name)] ?? null;
    }

    public function bearerToken(): ?string
    {
        $auth = $this->header('Authorization');
        if ($auth !== null && preg_match('/^Bearer\s+(\S+)$/i', trim($auth), $m) === 1) {
            return $m[1];
        }

        return null;
    }

    /**
     * Decoded JSON body.
     *
     * @return array<string, mixed>
     *
     * @throws HttpException when the body is not a JSON object
     */
    public function json(): array
    {
        if (trim($this->body) === '') {
            return [];
        }
        $data = json_decode($this->body, true);
        if (!is_array($data) || array_is_list($data) && $data !== []) {
            throw new HttpException(400, 'Request body must be a JSON object.');
        }

        /** @var array<string, mixed> $data */
        return $data;
    }

    /** @param array<string, string> $params */
    public function withParams(array $params): self
    {
        $copy = clone $this;
        $copy->params = $params;

        return $copy;
    }

    public function param(string $name): string
    {
        return $this->params[$name] ?? '';
    }
}
