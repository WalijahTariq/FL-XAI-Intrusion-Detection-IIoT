# PHP REST API: PHP 8.3 + Apache (mod_php), autoloading by Composer.
# Stage 1 uses the official Composer image; stage 2 is the runtime.

# ---- stage 1: Composer ------------------------------------------------------
FROM composer:2 AS vendor
WORKDIR /app
COPY composer.json ./
COPY src ./src
# The API has no third-party runtime packages (only PHP extensions), so the
# production autoloader is generated without dev tools (PHPUnit, PHPStan).
RUN composer dump-autoload --no-dev --optimize --classmap-authoritative

# ---- stage 2: runtime -------------------------------------------------------
FROM php:8.3-apache

RUN a2enmod rewrite headers \
 && sed -i 's/^ServerTokens .*/ServerTokens Prod/; s/^ServerSignature .*/ServerSignature Off/' /etc/apache2/conf-available/security.conf
COPY docker/apache.conf /etc/apache2/sites-available/000-default.conf
COPY docker/php.ini /usr/local/etc/php/conf.d/app.ini

WORKDIR /var/www/app
COPY --from=vendor /app/vendor ./vendor
COPY src ./src
COPY public ./public

# SQLite database lives in a volume mounted here; Apache runs as www-data
RUN mkdir -p /var/www/data && chown -R www-data:www-data /var/www/data
ENV DB_PATH=/var/www/data/app.sqlite \
    ML_SERVICE_URL=http://ml-service:5000 \
    RESULTS_PATH=/artifacts/results.json

EXPOSE 80
HEALTHCHECK --interval=10s --timeout=5s --start-period=10s --retries=5 \
  CMD php -r "exit(@file_get_contents('http://localhost/') === false ? 1 : 0);"
