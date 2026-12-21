"""HTTP API routes. Saved generation recipes and the default recipe."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any

from ..http_api import InvalidImageRequest, logger
from ..recipes import InvalidRecipeRequest, ProtectedRecipeError, RecipeNotFoundError


class RecipeRoutes:
    """Saved generation recipes and the default recipe."""

    def _get_recipes(self, target: Any, parts: list[str]) -> None:
        if target.query:
            raise InvalidImageRequest(
                "recipes does not accept query parameters"
            )
        self._json(HTTPStatus.OK, self.recipes.as_json(), revalidate=True)
        return

    def _post_recipes(self, payload: Any) -> None:
        try:
            recipe = self.recipes.create(payload)
        except InvalidRecipeRequest as exc:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_recipe",
                str(exc),
            )
            return
        except OSError:
            logger.exception("recipe creation failed")
            self._error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "recipe_store_error",
                "recipes are unavailable",
            )
            return
        self._json(
            HTTPStatus.CREATED,
            {"recipe": recipe.as_json()},
        )
        return

    def _put_recipe_or_defaults(self, is_defaults: Any, parts: Any, payload: Any) -> None:
        try:
            if is_defaults:
                self._json(
                    HTTPStatus.OK,
                    self.api._select_default_recipe(payload),
                )
                return
            recipe = self.api._update_generation_recipe(
                parts[2],
                payload,
            )
        except ProtectedRecipeError as exc:
            self._error(
                HTTPStatus.CONFLICT,
                "protected_recipe",
                str(exc),
            )
        except RecipeNotFoundError:
            self._error(
                HTTPStatus.NOT_FOUND,
                "recipe_not_found",
                "recipe not found",
            )
        except InvalidRecipeRequest as exc:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_recipe",
                str(exc),
            )
        except (OSError, ValueError, SystemExit) as exc:
            logger.exception("generation settings update failed")
            self._error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "settings_store_error",
                str(exc),
            )
        else:
            self._json(
                HTTPStatus.OK,
                {"recipe": recipe.as_json()},
            )

    def _delete_recipe(self, parts: Any) -> None:
        try:
            self.recipes.delete(parts[2])
        except ProtectedRecipeError as exc:
            self._error(
                HTTPStatus.CONFLICT,
                "protected_recipe",
                str(exc),
            )
            return
        except RecipeNotFoundError:
            self._error(
                HTTPStatus.NOT_FOUND,
                "recipe_not_found",
                "recipe not found",
            )
            return
        except OSError:
            logger.exception("recipe deletion failed")
            self._error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "recipe_store_error",
                "recipes are unavailable",
            )
            return
        self._headers(
            HTTPStatus.NO_CONTENT,
            "application/json",
            0,
        )
        return
