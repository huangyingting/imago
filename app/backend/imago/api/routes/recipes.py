"""ASGI routes: saved generation recipes and default recipe selection."""

from __future__ import annotations

from http import HTTPStatus

from starlette.responses import Response

from ...image_catalog import InvalidImageRequest
from ...recipes import InvalidRecipeRequest
from ..runtime import (
    ApiContext,
    ApiRoute,
    empty_response,
    error_response,
    json_response,
    server_error_response,
)
from ..schemas import (
    GenerationDefaultsWireResponse,
    RecipeEnvelope,
    RecipesListResponse,
    RecipeUpsertRequest,
    SelectDefaultRecipeRequest,
)


def get_recipes(ctx: ApiContext) -> Response:
    if ctx.raw_query:
        raise InvalidImageRequest("recipes does not accept query parameters")
    return json_response(
        ctx, HTTPStatus.OK, ctx.plane.recipes.as_json(), revalidate=True
    )


def post_recipes(ctx: ApiContext) -> Response:
    try:
        recipe = ctx.plane.recipes.create(ctx.body)
    except OSError:
        return server_error_response(
            "recipe_store_error",
            "recipes are unavailable",
            "recipe creation failed",
            close_connection=True,
        )
    return json_response(ctx, HTTPStatus.CREATED, {"recipe": recipe.as_json()})


def put_defaults(ctx: ApiContext) -> Response:
    try:
        payload = ctx.defaults_service.select_default_recipe(ctx.body)
    except InvalidRecipeRequest as exc:
        return error_response(
            HTTPStatus.BAD_REQUEST,
            "invalid_recipe",
            str(exc),
            close_connection=True,
        )
    except (OSError, ValueError, SystemExit) as exc:
        return server_error_response(
            "settings_store_error",
            str(exc),
            "generation settings update failed",
            close_connection=True,
        )
    return json_response(ctx, HTTPStatus.OK, payload)


def put_recipe(ctx: ApiContext) -> Response:
    try:
        recipe = ctx.defaults_service.update_recipe(ctx.parts[2], ctx.body)
    except InvalidRecipeRequest as exc:
        return error_response(
            HTTPStatus.BAD_REQUEST,
            "invalid_recipe",
            str(exc),
            close_connection=True,
        )
    except (OSError, ValueError, SystemExit) as exc:
        return server_error_response(
            "settings_store_error",
            str(exc),
            "generation settings update failed",
            close_connection=True,
        )
    return json_response(ctx, HTTPStatus.OK, {"recipe": recipe.as_json()})


def delete_recipe(ctx: ApiContext) -> Response:
    try:
        ctx.plane.recipes.delete(ctx.parts[2])
    except OSError:
        return server_error_response(
            "recipe_store_error",
            "recipes are unavailable",
            "recipe deletion failed",
        )
    return empty_response(HTTPStatus.NO_CONTENT)


ROUTES: tuple[ApiRoute, ...] = (
    ApiRoute(
        method="GET",
        openapi_path="/v1/recipes",
        matches=lambda path, _q, _p: path == "/v1/recipes",
        handler=get_recipes,
        summary="List saved generation recipes",
        tag="recipes",
        response_model=RecipesListResponse,
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/recipes",
        matches=lambda path, _q, _p: path == "/v1/recipes",
        handler=post_recipes,
        summary="Create a new saved recipe",
        tag="recipes",
        body_kind="json",
        request_model=RecipeUpsertRequest,
        response_model=RecipeEnvelope,
        response_status=int(HTTPStatus.CREATED),
    ),
    ApiRoute(
        method="PUT",
        openapi_path="/v1/defaults",
        matches=lambda path, _q, _p: path == "/v1/defaults",
        handler=put_defaults,
        summary="Select the active default recipe and return updated defaults",
        tag="recipes",
        requires=("job_config",),
        body_kind="json",
        request_model=SelectDefaultRecipeRequest,
        response_model=GenerationDefaultsWireResponse,
    ),
    ApiRoute(
        method="PUT",
        openapi_path="/v1/recipes/{recipe_id}",
        matches=lambda _path, _q, parts: len(parts) == 3 and parts[:2] == ["v1", "recipes"],
        handler=put_recipe,
        summary="Update an existing saved recipe",
        tag="recipes",
        body_kind="json",
        request_model=RecipeUpsertRequest,
        response_model=RecipeEnvelope,
    ),
    ApiRoute(
        method="DELETE",
        openapi_path="/v1/recipes/{recipe_id}",
        matches=lambda _path, q, parts: len(parts) == 3 and parts[:2] == ["v1", "recipes"] and not q,
        handler=delete_recipe,
        summary="Delete a saved recipe",
        tag="recipes",
        response_status=int(HTTPStatus.NO_CONTENT),
    ),
)
