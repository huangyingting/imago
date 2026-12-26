"""HTTP API routes. Saved generation recipes and the default recipe."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any

from ..image_catalog import InvalidImageRequest
from ..recipes import InvalidRecipeRequest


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
        except OSError:
            self._server_error(
                "recipe_store_error",
                "recipes are unavailable",
                "recipe creation failed",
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
                    self.api.defaults_service.select_default_recipe(payload),
                )
                return
            recipe = self.api.defaults_service.update_recipe(
                parts[2],
                payload,
            )
        except InvalidRecipeRequest as exc:
            self._error(
                HTTPStatus.BAD_REQUEST,
                "invalid_recipe",
                str(exc),
            )
        except (OSError, ValueError, SystemExit) as exc:
            self._server_error(
                "settings_store_error",
                str(exc),
                "generation settings update failed",
            )
        else:
            self._json(
                HTTPStatus.OK,
                {"recipe": recipe.as_json()},
            )

    def _delete_recipe(self, parts: Any) -> None:
        try:
            self.recipes.delete(parts[2])
        except OSError:
            self._server_error(
                "recipe_store_error",
                "recipes are unavailable",
                "recipe deletion failed",
            )
            return
        self._headers(
            HTTPStatus.NO_CONTENT,
            "application/json",
            0,
        )
        return
