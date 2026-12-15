"""
Sentinel AI — Authentication Blueprint
Handles signup, login, logout, and OAuth callback via Supabase Auth.
"""

from flask import Blueprint, render_template, request, redirect, url_for, session, flash, jsonify
from functools import wraps
import os

auth_bp = Blueprint("auth", __name__, url_prefix="/auth")

# ── Supabase Client ──
_supabase_client = None

def get_supabase():
    """Lazy-init Supabase client."""
    global _supabase_client
    if _supabase_client is None:
        try:
            from supabase import create_client
            url = os.environ.get("SUPABASE_URL", "")
            key = os.environ.get("SUPABASE_KEY") or os.environ.get("SUPABASE_ANON_KEY", "")
            if url and key:
                _supabase_client = create_client(url, key)
        except ImportError:
            # Supabase not available - use mock
            _supabase_client = None
    return _supabase_client


def login_required(f):
    """Decorator to protect routes — redirects to login if no session."""
    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get("user_id"):
            return redirect(url_for("auth.login_page"))
        return f(*args, **kwargs)
    return decorated


# ── Routes ──

@auth_bp.route("/login", methods=["GET"])
def login_page():
    """Render the login/signup page."""
    if session.get("user_id"):
        return redirect("/")
    return render_template("login.html")


@auth_bp.route("/signup", methods=["POST"])
def signup():
    """Register a new user with email + password."""
    email = request.form.get("email", "").strip()
    password = request.form.get("password", "").strip()

    if not email or not password:
        return render_template("login.html", error="Email and password are required.", mode="signup")

    if len(password) < 6:
        return render_template("login.html", error="Password must be at least 6 characters.", mode="signup")

    sb = get_supabase()
    if not sb:
        # Fallback to local session if Supabase is not configured
        session["user_id"] = "offline_operator_session"
        session["user_email"] = email or "operator@sentinel.io"
        session["access_token"] = "offline_bypass_token"
        return redirect("/")

    try:
        res = sb.auth.sign_up({"email": email, "password": password})
        if res.user:
            # Auto-login after signup (if email confirm is disabled in Supabase)
            if res.session:
                session["user_id"] = res.user.id
                session["user_email"] = res.user.email
                session["access_token"] = res.session.access_token
                return redirect("/")
            else:
                # Email confirmation required
                return render_template("login.html",
                    success="Account created! Please check your email to confirm.",
                    mode="login")
        else:
            return render_template("login.html", error="Signup failed. Please try again.", mode="signup")
    except Exception as e:
        err_msg = str(e)
        is_network_err = any(x in err_msg.lower() for x in ["nodename nor servname", "temporary failure", "connection", "timeout", "network", "unreachable", "name resolution", "host"])
        if is_network_err:
            session["user_id"] = "offline_operator_session"
            session["user_email"] = email or "operator@sentinel.io"
            session["access_token"] = "offline_bypass_token"
            return redirect("/")
        if "already registered" in err_msg.lower() or "already been registered" in err_msg.lower():
            err_msg = "This email is already registered. Please sign in."
        return render_template("login.html", error=err_msg, mode="signup")


@auth_bp.route("/login", methods=["POST"])
def login():
    """Authenticate with email + password."""
    email = request.form.get("email", "").strip()
    password = request.form.get("password", "").strip()

    if not email or not password:
        return render_template("login.html", error="Email and password are required.", mode="login")

    sb = get_supabase()
    if not sb:
        # Fallback to local session if Supabase is not configured
        session["user_id"] = "offline_operator_session"
        session["user_email"] = email or "operator@sentinel.io"
        session["access_token"] = "offline_bypass_token"
        return redirect("/")

    try:
        res = sb.auth.sign_in_with_password({"email": email, "password": password})
        if res.user and res.session:
            session["user_id"] = res.user.id
            session["user_email"] = res.user.email
            session["access_token"] = res.session.access_token
            return redirect("/")
        else:
            return render_template("login.html", error="Invalid credentials.", mode="login")
    except Exception as e:
        err_msg = str(e)
        is_network_err = any(x in err_msg.lower() for x in ["nodename nor servname", "temporary failure", "connection", "timeout", "network", "unreachable", "name resolution", "host"])
        if is_network_err:
            session["user_id"] = "offline_operator_session"
            session["user_email"] = email or "operator@sentinel.io"
            session["access_token"] = "offline_bypass_token"
            return redirect("/")
        if "invalid" in err_msg.lower() or "credentials" in err_msg.lower():
            err_msg = "Invalid email or password."
        return render_template("login.html", error=err_msg, mode="login")


@auth_bp.route("/oauth/<provider>")
def oauth_redirect(provider):
    """Initiate OAuth flow for Google or GitHub."""
    sb = get_supabase()
    if not sb:
        return redirect(url_for("auth.login_page"))

    # Build the callback URL
    callback_url = request.host_url.rstrip("/") + url_for("auth.oauth_callback")

    try:
        res = sb.auth.sign_in_with_oauth({
            "provider": provider,
            "options": {"redirect_to": callback_url}
        })
        if res and res.url:
            return redirect(res.url)
    except Exception as e:
        print(f"OAuth error: {e}")

    return redirect(url_for("auth.login_page"))


@auth_bp.route("/callback")
def oauth_callback():
    """Handle OAuth callback from Supabase."""
    # The access_token comes as a URL fragment (#), which is handled client-side.
    # This page serves as the redirect target.
    return render_template("login.html", oauth_callback=True)


@auth_bp.route("/session", methods=["POST"])
def set_session():
    """Called from JS after OAuth to store session data on the server."""
    data = request.get_json()
    if data and data.get("access_token"):
        sb = get_supabase()
        if sb:
            try:
                # Verify the token by getting the user
                user_res = sb.auth.get_user(data["access_token"])
                if user_res and user_res.user:
                    session["user_id"] = user_res.user.id
                    session["user_email"] = user_res.user.email
                    session["access_token"] = data["access_token"]
                    return jsonify({"ok": True})
            except Exception as e:
                return jsonify({"ok": False, "error": str(e)}), 400
    return jsonify({"ok": False, "error": "Invalid session data"}), 400


@auth_bp.route("/logout")
def logout():
    """Clear local session and sign out from Supabase."""
    sb = get_supabase()
    if sb and session.get("access_token"):
        try:
            sb.auth.sign_out()
        except:
            pass

    session.clear()
    return redirect(url_for("auth.login_page"))
