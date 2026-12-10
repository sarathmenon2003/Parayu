"""Typed exceptions for the Swiggy Instamart MCP integration."""

from __future__ import annotations


class SwiggyMCPError(Exception):
    """Base error for Swiggy Instamart MCP operations."""


class AuthenticationError(SwiggyMCPError):
    """Raised when OAuth 2.1 authentication or token refresh fails."""


class TokenExpiredError(AuthenticationError):
    """Raised when stored access and refresh tokens are expired or missing."""


class ToolPermissionError(SwiggyMCPError):
    """Raised when a tool call is blocked by the application-level allowlist."""


class ToolExecutionError(SwiggyMCPError):
    """Raised when an MCP tool call fails or returns an error payload."""


class SwiggyTimeoutError(SwiggyMCPError):
    """Raised when an MCP connection or tool invocation times out."""


class RateLimitError(SwiggyMCPError):
    """Raised when the MCP server indicates rate limiting (HTTP 429)."""


class AddressRequiredError(SwiggyMCPError):
    """Raised when no serviceable delivery address is available or selected."""


class ProductNotFoundError(SwiggyMCPError):
    """Raised when a requested product cannot be found or matched."""


class SyncApprovalError(SwiggyMCPError):
    """Raised when cart synchronization lacks exact user approval."""


class ConcurrentCartModificationError(SwiggyMCPError):
    """Raised when the remote cart changed externally since last inspection."""
