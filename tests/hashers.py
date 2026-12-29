"""Password hashing for tests: Django's default algorithm with a single iteration."""

from django.contrib.auth.hashers import PBKDF2PasswordHasher


class SingleIterationHasher(PBKDF2PasswordHasher):
    iterations = 1
