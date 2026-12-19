<?php

declare(strict_types=1);

namespace App\Service;

use App\Http\HttpException;

/**
 * User registration and login with bearer tokens.
 * Passwords are stored with password_hash(); tokens are random and only their
 * SHA-256 hash is stored, so a copied database does not reveal valid tokens.
 */
final class AuthService
{
    public function __construct(private readonly Database $db, private readonly int $tokenTtl = 86400)
    {
    }

    /**
     * @return array{user: array<string, mixed>, token: string}
     */
    public function register(string $name, string $email, string $password): array
    {
        $name = trim($name);
        $email = strtolower(trim($email));
        if ($name === '' || mb_strlen($name) > 80) {
            throw new HttpException(422, 'Name is required (at most 80 characters).');
        }
        if (filter_var($email, FILTER_VALIDATE_EMAIL) === false) {
            throw new HttpException(422, 'A valid email address is required.');
        }
        if (strlen($password) < 8) {
            throw new HttpException(422, 'Password must be at least 8 characters.');
        }
        $exists = $this->db->pdo->prepare('SELECT 1 FROM users WHERE email = ?');
        $exists->execute([$email]);
        if ($exists->fetchColumn() !== false) {
            throw new HttpException(409, 'An account with this email already exists.');
        }
        $stmt = $this->db->pdo->prepare(
            'INSERT INTO users (name, email, password_hash, created_at) VALUES (?, ?, ?, ?)'
        );
        $stmt->execute([$name, $email, password_hash($password, PASSWORD_DEFAULT), gmdate('c')]);
        $id = (int) $this->db->pdo->lastInsertId();

        return ['user' => $this->userById($id), 'token' => $this->issueToken($id)];
    }

    /**
     * @return array{user: array<string, mixed>, token: string}
     */
    public function login(string $email, string $password): array
    {
        $stmt = $this->db->pdo->prepare('SELECT id, password_hash FROM users WHERE email = ?');
        $stmt->execute([strtolower(trim($email))]);
        $row = $stmt->fetch();
        if (!is_array($row) || !password_verify($password, (string) $row['password_hash'])) {
            throw new HttpException(401, 'Wrong email or password.');
        }
        $id = (int) $row['id'];

        return ['user' => $this->userById($id), 'token' => $this->issueToken($id)];
    }

    /**
     * The logged-in user for a bearer token, or an HTTP 401 error.
     *
     * @return array<string, mixed>
     */
    public function userFromToken(?string $token): array
    {
        if ($token === null || $token === '') {
            throw new HttpException(401, 'Login required.');
        }
        $stmt = $this->db->pdo->prepare('SELECT user_id FROM tokens WHERE token_hash = ? AND expires_at > ?');
        $stmt->execute([hash('sha256', $token), time()]);
        $userId = $stmt->fetchColumn();
        if ($userId === false) {
            throw new HttpException(401, 'Session expired or invalid. Please log in again.');
        }

        return $this->userById((int) $userId);
    }

    public function logout(string $token): void
    {
        $this->db->pdo->prepare('DELETE FROM tokens WHERE token_hash = ?')->execute([hash('sha256', $token)]);
    }

    private function issueToken(int $userId): string
    {
        $token = bin2hex(random_bytes(32));
        $this->db->pdo->prepare('DELETE FROM tokens WHERE expires_at <= ?')->execute([time()]);
        $this->db->pdo->prepare('INSERT INTO tokens (token_hash, user_id, expires_at) VALUES (?, ?, ?)')
            ->execute([hash('sha256', $token), $userId, time() + $this->tokenTtl]);

        return $token;
    }

    /** @return array<string, mixed> */
    private function userById(int $id): array
    {
        $stmt = $this->db->pdo->prepare('SELECT id, name, email, created_at FROM users WHERE id = ?');
        $stmt->execute([$id]);
        $row = $stmt->fetch();
        if (!is_array($row)) {
            throw new HttpException(404, 'User not found.');
        }
        $row['id'] = (int) $row['id'];

        return $row;
    }
}
