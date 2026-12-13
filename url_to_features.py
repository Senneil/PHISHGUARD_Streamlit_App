"""
PHISHGUARD - convert a URL into the 30 dataset features.

Applies the rules of Mohammad, Thabtah and McCluskey ("Phishing Websites Features")
and codes each one as 1 = legitimate, 0 = suspicious, -1 = phishing.

Returns two things:
  features : dict  {feature name: -1 / 0 / 1}
  details  : dict  {feature name: short human-readable reason}
"""
import re
import socket
import ssl
from datetime import datetime
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

try:
    import whois
except ImportError:          # python-whois not installed -> domain checks become "unknown"
    whois = None

SHORTENERS = (r"bit\.ly|goo\.gl|tinyurl|ow\.ly|\bt\.co\b|is\.gd|buff\.ly|adf\.ly|bitly\.com|"
              r"cutt\.ly|shorturl\.at|rebrand\.ly|tiny\.cc|tr\.im|cli\.gs|qr\.net|v\.gd")

# Features whose 2010-2012 data sources no longer exist (Alexa, PageRank, etc.)
UNAVAILABLE = ["WebsiteTraffic", "PageRank", "GoogleIndex", "LinksPointingToPage", "StatsReport"]

PAGE_FEATURES = ["Favicon", "RequestURL", "AnchorURL", "LinksInScriptTags", "ServerFormHandler",
                 "InfoEmail", "StatusBarCust", "DisableRightClick", "UsingPopupWindow",
                 "IframeRedirection"]

# Plain-language label for each feature, used by the app
LABELS = {
    "UsingIP": "IP address instead of a domain name",
    "LongURL": "URL length",
    "ShortURL": "URL shortening service",
    "Symbol@": "'@' symbol in the URL",
    "Redirecting//": "'//' redirect inside the URL path",
    "PrefixSuffix-": "Dash (-) in the domain name",
    "SubDomains": "Number of subdomains",
    "HTTPS": "HTTPS and SSL certificate",
    "DomainRegLen": "Domain registration length",
    "Favicon": "Favicon loaded from another site",
    "NonStdPort": "Non-standard port",
    "HTTPSDomainURL": "'https' written inside the domain name",
    "RequestURL": "Images/media loaded from other sites",
    "AnchorURL": "Links that go to other sites or nowhere",
    "LinksInScriptTags": "Script/meta/link tags pointing to other sites",
    "ServerFormHandler": "Where forms send their data",
    "InfoEmail": "Page sends information by e-mail",
    "AbnormalURL": "Domain missing from WHOIS record",
    "WebsiteForwarding": "Number of redirects",
    "StatusBarCust": "Status bar hidden with JavaScript",
    "DisableRightClick": "Right-click disabled",
    "UsingPopupWindow": "Pop-up windows",
    "IframeRedirection": "Hidden iframe",
    "AgeofDomain": "Age of the domain",
    "DNSRecording": "DNS record exists",
    "WebsiteTraffic": "Website traffic rank",
    "PageRank": "Google PageRank",
    "GoogleIndex": "Indexed by Google",
    "LinksPointingToPage": "Links pointing to the page",
    "StatsReport": "In phishing statistics reports",
}

GROUPS = {
    "Address bar": ["UsingIP", "LongURL", "ShortURL", "Symbol@", "Redirecting//", "PrefixSuffix-",
                    "SubDomains", "HTTPS", "NonStdPort", "HTTPSDomainURL"],
    "Domain (WHOIS / DNS)": ["DomainRegLen", "AgeofDomain", "DNSRecording", "AbnormalURL"],
    "Page content": PAGE_FEATURES + ["WebsiteForwarding"],
    "Not available today": UNAVAILABLE,
}


def _pct_rule(pct, low, high):
    """Under low% -> 1 (legit), low..high% -> 0 (suspicious), over high% -> -1 (phishing)."""
    if pct < low:
        return 1
    return 0 if pct <= high else -1


def _base(host):
    return host[4:] if host.startswith("www.") else host


def _external(link, host):
    """True if a link points to a different website."""
    h = urlparse(link).netloc.lower().split(":")[0]
    return bool(h) and _base(host) not in h


def _first(d):
    return d[0] if isinstance(d, list) and d else d


UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0 Safari/537.36")


def url_to_features(url, online=True, timeout=6):
    """online=False skips the network (certificate, DNS, WHOIS, page download).

    Returns (features, details, info) where info holds the input URL, the final URL after
    redirects / link shorteners, and the downloaded page (for the extra modern checks).
    """
    url = url.strip()
    if not re.match(r"^https?://", url, re.I):
        url = "http://" + url
    input_url = url
    input_host = (urlparse(url).hostname or "").lower()

    # Download first, so shortened links and redirects are followed to the real website
    html, soup, redirects, status = "", None, 0, None
    if online:
        try:
            r = requests.get(url, timeout=timeout, allow_redirects=True,
                             headers={"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"})
            html, redirects, status = r.text, len(r.history), r.status_code
            soup = BeautifulSoup(html, "html.parser")
            if r.url:
                url = r.url                      # analyse the website the user actually lands on
        except Exception:
            pass

    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    f, d = {}, {}
    info = {"input_url": input_url, "final_url": url, "soup": soup, "status": status,
            "redirected": host != input_host}

    # ---- 1. Address-bar features (URL only) ----
    is_ip = re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host) or "0x" in host
    f["UsingIP"] = -1 if is_ip else 1
    d["UsingIP"] = "Host is an IP address" if is_ip else "Uses a domain name"

    n = len(input_url)
    f["LongURL"] = 1 if n < 54 else (0 if n <= 75 else -1)
    d["LongURL"] = f"{n} characters (<54 safe, 54-75 suspicious, >75 phishing)"

    short = re.search(SHORTENERS, input_host) or re.search(SHORTENERS, host)
    f["ShortURL"] = -1 if short else 1
    d["ShortURL"] = f"Shortener detected ({short.group(0)})" if short else "No shortener"

    at = "@" in input_url or "@" in url
    f["Symbol@"] = -1 if at else 1
    d["Symbol@"] = "Contains '@'" if at else "No '@'"

    pos = input_url.rfind("//")
    f["Redirecting//"] = -1 if pos > 7 else 1
    d["Redirecting//"] = "Extra '//' found in path" if pos > 7 else "No extra '//'"

    f["PrefixSuffix-"] = -1 if "-" in host else 1
    d["PrefixSuffix-"] = "Domain contains '-'" if "-" in host else "No dash in domain"

    dots = _base(host).count(".")
    f["SubDomains"] = 1 if dots <= 1 else (0 if dots == 2 else -1)
    d["SubDomains"] = f"{dots} dot(s) after removing 'www.'"

    try:
        port = parsed.port
    except ValueError:
        port = -1
    f["NonStdPort"] = -1 if port not in (None, 80, 443) else 1
    d["NonStdPort"] = f"Port {port}" if port else "Default port"

    f["HTTPSDomainURL"] = -1 if "https" in host else 1
    d["HTTPSDomainURL"] = "'https' appears in the domain" if "https" in host else "OK"

    # HTTPS: valid certificate -> 1, https but certificate problem -> 0, no https -> -1
    if parsed.scheme != "https":
        f["HTTPS"], d["HTTPS"] = -1, "No HTTPS"
    elif not online:
        f["HTTPS"], d["HTTPS"] = 0, "HTTPS used, certificate not checked (offline mode)"
    else:
        try:
            ctx = ssl.create_default_context()
            with socket.create_connection((host, 443), timeout=timeout) as s:
                with ctx.wrap_socket(s, server_hostname=host) as ss:
                    issuer = dict(x[0] for x in ss.getpeercert().get("issuer", []))
            f["HTTPS"] = 1
            d["HTTPS"] = f"Valid certificate ({issuer.get('organizationName', 'trusted issuer')})"
        except Exception as e:
            f["HTTPS"], d["HTTPS"] = 0, f"HTTPS used but certificate check failed ({type(e).__name__})"

    # ---- 2. Domain features (DNS / WHOIS); 0 = unknown ----
    for k in ["DomainRegLen", "AgeofDomain", "AbnormalURL"]:
        f[k], d[k] = 0, "Unknown (WHOIS not available)"
    f["DNSRecording"], d["DNSRecording"] = 0, "Not checked (offline mode)"

    if online and host:
        try:
            socket.gethostbyname(host)
            f["DNSRecording"], d["DNSRecording"] = 1, "Domain resolves"
        except Exception:
            f["DNSRecording"], d["DNSRecording"] = -1, "No DNS record found"

        if whois is not None and not is_ip:
            try:
                w = whois.whois(_base(host))
                created, expires = _first(w.creation_date), _first(w.expiration_date)
                now = datetime.now()
                if isinstance(created, datetime):
                    age = (now - created.replace(tzinfo=None)).days
                    f["AgeofDomain"] = 1 if age >= 180 else -1
                    d["AgeofDomain"] = f"{age} days old (>=180 days is safe)"
                if isinstance(expires, datetime):
                    left = (expires.replace(tzinfo=None) - now).days
                    f["DomainRegLen"] = -1 if left <= 365 else 1
                    d["DomainRegLen"] = f"Expires in {left} days (<=1 year is phishing-like)"
                f["AbnormalURL"] = 1 if w.domain_name else -1
                d["AbnormalURL"] = "Domain found in WHOIS" if w.domain_name else "Domain not in WHOIS"
            except Exception:
                pass

    # ---- 3. Page-content features (page downloaded above) ----
    if soup is not None:
        icon = soup.find("link", rel=lambda v: v and "icon" in " ".join(v).lower())
        ext_icon = bool(icon) and _external(urljoin(url, icon.get("href", "")), host)
        f["Favicon"] = -1 if ext_icon else 1
        d["Favicon"] = "Favicon from another domain" if ext_icon else "Favicon from same site / none"

        objs = [t.get("src") for t in soup.find_all(["img", "video", "audio"]) if t.get("src")]
        ext = sum(_external(urljoin(url, s), host) for s in objs)
        pct = 100 * ext / len(objs) if objs else 0
        f["RequestURL"] = _pct_rule(pct, 22, 61) if objs else 1
        d["RequestURL"] = f"{ext}/{len(objs)} media external ({pct:.0f}%)"

        anchors = [a.get("href", "") for a in soup.find_all("a")]
        bad = sum(h.startswith("#") or "javascript" in h.lower() or _external(urljoin(url, h), host)
                  for h in anchors)
        pct = 100 * bad / len(anchors) if anchors else 0
        f["AnchorURL"] = _pct_rule(pct, 31, 67) if anchors else 1
        d["AnchorURL"] = f"{bad}/{len(anchors)} links external or empty ({pct:.0f}%)"

        tags = [t.get("href") or t.get("src") or t.get("content")
                for t in soup.find_all(["meta", "script", "link"])]
        tags = [t for t in tags if t and t.startswith("http")]
        ext = sum(_external(t, host) for t in tags)
        pct = 100 * ext / len(tags) if tags else 0
        f["LinksInScriptTags"] = _pct_rule(pct, 17, 81) if tags else 1
        d["LinksInScriptTags"] = f"{ext}/{len(tags)} tag links external ({pct:.0f}%)"

        forms = [fm.get("action", "") for fm in soup.find_all("form")]
        if any(a.strip() in ("", "about:blank") for a in forms):
            f["ServerFormHandler"], d["ServerFormHandler"] = -1, "A form has an empty action"
        elif any(_external(urljoin(url, a), host) for a in forms):
            f["ServerFormHandler"], d["ServerFormHandler"] = 0, "A form sends data to another domain"
        else:
            f["ServerFormHandler"] = 1
            d["ServerFormHandler"] = f"{len(forms)} form(s), all on the same site" if forms else "No forms"

        low = html.lower()
        checks = {
            "InfoEmail": ("mailto:" in low or "mail(" in low, "Uses mailto: / mail()"),
            "StatusBarCust": (bool(re.search(r"onmouseover\s*=.*window\.status", low)),
                              "Changes status bar on mouse-over"),
            "DisableRightClick": ("event.button==2" in low.replace(" ", "") or "contextmenu" in low,
                                  "Blocks right-click"),
            "UsingPopupWindow": ("window.open" in low or "prompt(" in low, "Opens pop-ups / prompts"),
            "IframeRedirection": (soup.find("iframe") is not None, "Contains an iframe"),
        }
        for k, (hit, msg) in checks.items():
            f[k] = -1 if hit else 1
            d[k] = msg if hit else "Not found"
    else:
        reason = "Page not downloaded (offline mode)" if not online else "Page could not be downloaded"
        for k in PAGE_FEATURES:
            f[k], d[k] = 0, reason

    f["WebsiteForwarding"] = 0 if redirects <= 1 else 1      # dataset codes this one as 0 / 1
    d["WebsiteForwarding"] = f"{redirects} redirect(s)"

    # ---- 4. Features whose data sources no longer exist -> 0 (unknown) ----
    for k in UNAVAILABLE:
        f[k], d[k] = 0, "Service no longer exists - set to 0 (unknown)"

    return f, d, info
