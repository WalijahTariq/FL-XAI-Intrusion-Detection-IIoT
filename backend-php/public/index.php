<?php

declare(strict_types=1);

// Front controller: every request is routed here by Apache (see docker/apache.conf).
require __DIR__ . '/../vendor/autoload.php';

use App\App;
use App\Config;
use App\Http\Request;
use App\Service\Database;
use App\Service\HttpMlClient;

$config = Config::fromEnv();
$app = new App($config, new Database($config->databasePath), new HttpMlClient($config->mlServiceUrl));
$app->handle(Request::fromGlobals())->send();
