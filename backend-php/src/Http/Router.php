<?php

declare(strict_types=1);

namespace App\Http;

/**
 * Minimal router: "GET /api/catalog/{id}" style patterns mapped to handlers.
 */
final class Router
{
    /** @var list<array{method: string, regex: string, names: list<string>, handler: callable(Request): Response}> */
    private array $routes = [];

    /** @param callable(Request): Response $handler */
    public function add(string $method, string $pattern, callable $handler): void
    {
        preg_match_all('/\{(\w+)\}/', $pattern, $m);
        $regex = '#^' . preg_replace('/\\\\\{\w+\\\\\}/', '([^/]+)', preg_quote($pattern, '#')) . '$#';
        $this->routes[] = [
            'method' => strtoupper($method),
            'regex' => $regex,
            'names' => $m[1],
            'handler' => $handler,
        ];
    }

    public function dispatch(Request $request): Response
    {
        $path = rtrim($request->path, '/') ?: '/';
        $pathMatched = false;
        foreach ($this->routes as $route) {
            if (preg_match($route['regex'], $path, $m) !== 1) {
                continue;
            }
            $pathMatched = true;
            if ($route['method'] !== $request->method) {
                continue;
            }
            $values = array_map('rawurldecode', array_slice($m, 1));
            $params = array_combine($route['names'], $values);

            return ($route['handler'])($request->withParams($params));
        }

        return $pathMatched
            ? Response::error(405, 'Method not allowed')
            : Response::error(404, 'Not found: ' . $request->method . ' ' . $path);
    }
}
