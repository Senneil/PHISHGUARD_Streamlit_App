"""
PHISHGUARD - extra checks for modern phishing techniques.

The dataset (2010-2012) cannot describe some of today's most common phishing tricks:
valid HTTPS certificates, brand names inside fake domains, free website hosting,
cheap top-level domains and fake login pages. These rule-based checks are run
NEXT TO the Gradient Boosting model and are reported separately from it.

Each check returns (level, title, reason) where level is "high" or "medium".
"""
import re
from urllib.parse import urlparse

import tldextract

_extract = tldextract.TLDExtract(suffix_list_urls=())      # bundled list, works offline

# brand -> official registered domains
BRANDS = {
    "paypal": ["paypal.com", "paypalobjects.com", "paypal.me"],
    "apple": ["apple.com", "icloud.com"],
    "icloud": ["icloud.com", "apple.com"],
    "microsoft": ["microsoft.com", "microsoftonline.com", "live.com", "office.com", "outlook.com",
                  "office365.com", "microsoft365.com", "windows.net", "azure.com", "bing.com"],
    "office365": ["office365.com", "office.com", "microsoft.com"],
    "outlook": ["outlook.com", "live.com", "office.com", "microsoft.com"],
    "google": ["google.com", "google.com.ph", "gmail.com", "youtube.com", "googleusercontent.com",
               "gstatic.com", "googleapis.com"],
    "gmail": ["gmail.com", "google.com"],
    "facebook": ["facebook.com", "fb.com", "meta.com", "messenger.com", "fbcdn.net"],
    "instagram": ["instagram.com"],
    "whatsapp": ["whatsapp.com", "whatsapp.net"],
    "netflix": ["netflix.com"],
    "amazon": ["amazon.com", "amazon.co.uk", "amazon.co.jp", "amazon.de", "amazonaws.com"],
    "metamask": ["metamask.io"],
    "binance": ["binance.com"],
    "coinbase": ["coinbase.com"],
    "steam": ["steampowered.com", "steamcommunity.com"],
    "dhl": ["dhl.com"],
    "fedex": ["fedex.com"],
    # Philippine banks, wallets and shops
    "bdo": ["bdo.com.ph"],
    "bpi": ["bpi.com.ph"],
    "metrobank": ["metrobank.com.ph"],
    "landbank": ["landbank.com"],
    "unionbank": ["unionbankph.com"],
    "securitybank": ["securitybank.com"],
    "chinabank": ["chinabank.ph"],
    "rcbc": ["rcbc.com"],
    "pnb": ["pnb.com.ph"],
    "gcash": ["gcash.com"],
    "paymaya": ["paymaya.com", "maya.ph"],
    "shopee": ["shopee.ph", "shopee.com", "shopee.sg"],
    "lazada": ["lazada.com.ph", "lazada.com"],
    "lbc": ["lbcexpress.com"],
}
SHORT_BRANDS = {"bdo", "bpi", "pnb", "lbc", "dhl", "rcbc"}    # must match a whole word

KEYWORDS = ["login", "log-in", "signin", "sign-in", "verify", "verification", "account", "secure",
            "update", "confirm", "unlock", "suspend", "recover", "restore", "wallet", "support",
            "billing", "payment", "authenticate", "auth", "validate", "reward", "claim", "bonus",
            "password", "reset", "webscr", "kyc"]

# Free hosting, website builders and tunnels often used for phishing pages
FREE_HOSTS = ["web.app", "firebaseapp.com", "netlify.app", "vercel.app", "pages.dev", "workers.dev",
              "github.io", "gitlab.io", "glitch.me", "repl.co", "replit.app", "herokuapp.com",
              "onrender.com", "weebly.com", "wixsite.com", "000webhostapp.com", "blogspot.com",
              "sites.google.com", "forms.gle", "docs.google.com/forms", "ngrok.io", "ngrok-free.app",
              "trycloudflare.com", "square.site", "webflow.io", "framer.app", "framer.website",
              "godaddysites.com", "mystrikingly.com", "jimdosite.com", "wordpress.com",
              "azurewebsites.net", "appspot.com", "ipfs.io", "dweb.link", "surge.sh", "r2.dev",
              "translate.goog", "my.canva.site", "notion.site", "carrd.co", "typedream.app"]

RISKY_TLDS = {"xyz", "top", "tk", "ml", "ga", "cf", "gq", "icu", "buzz", "click", "cyou", "sbs",
              "cfd", "rest", "monster", "work", "support", "lol", "quest", "beauty", "hair", "bond",
              "zip", "mov", "country", "kim", "loan", "win", "bid", "vip", "pw", "su"}


def _tokens(text):
    return [t for t in re.split(r"[^a-z0-9]+", text.lower()) if t]


def _brands_in(text):
    """Brands that appear in a piece of text (whole words, or prefixes for long brand names)."""
    found = set()
    for tok in _tokens(text):
        for b in BRANDS:
            if tok == b or (b not in SHORT_BRANDS and len(b) >= 5 and b in tok):
                found.add(b)
    return found


def _is_official(brand, registered):
    return registered in BRANDS[brand]


def modern_checks(input_url, final_url, soup=None):
    results = []
    for url in dict.fromkeys([input_url, final_url]):       # check both if a redirect happened
        p = urlparse(url if re.match(r"^https?://", url, re.I) else "http://" + url)
        host = (p.hostname or "").lower()
        ext = _extract(host)
        registered = f"{ext.domain}.{ext.suffix}" if ext.suffix else ext.domain
        host_path = host + p.path.lower()

        # 1. Brand name in the address, but the site is not the brand's official domain
        brands_host = {b for b in _brands_in(host) if not _is_official(b, registered)}
        if brands_host:
            b = sorted(brands_host)[0]
            # exact brand name with another ending (e.g. bdo.global) can be a different company
            level = "medium" if ext.domain == b else "high"
            results.append((level, f"Uses the name '{b}' but is not an official {b} site",
                            f"Registered domain is {registered}; official: {', '.join(BRANDS[b])}"))
        else:
            brands_path = {b for b in _brands_in(p.path + " " + p.query) if not _is_official(b, registered)}
            kw = [k for k in KEYWORDS if k in host_path]
            if brands_path and kw:
                b = sorted(brands_path)[0]
                results.append(("high", f"Mentions '{b}' with '{kw[0]}' on a non-{b} site",
                                f"{registered} is not an official {b} domain"))

        # 2. Login / account keywords in the main domain name (not in subdomains like login.yahoo.com)
        kw_host = [k for k in KEYWORDS if k in ext.domain]
        if kw_host and not any(_is_official(b, registered) for b in BRANDS):
            results.append(("medium", "Security / login words in the domain name",
                            f"Found: {', '.join(kw_host[:4])}"))

        # 3. Free hosting, site builders and tunnels
        fh = next((h for h in FREE_HOSTS
                   if (h in host_path if "/" in h else (host == h or host.endswith("." + h)))), None)
        if fh:
            results.append(("medium", "Hosted on a free website / hosting service",
                            f"{fh} lets anyone publish a page in minutes"))

        # 4. Cheap top-level domains often abused for phishing
        tld = ext.suffix.split(".")[-1] if ext.suffix else ""
        if tld in RISKY_TLDS:
            results.append(("medium", f"Uses a top-level domain often abused for phishing (.{tld})",
                            "Cheap or free domains are popular with phishers"))

        # 5. Punycode (look-alike letters, e.g. pаypal with a Cyrillic 'а')
        if "xn--" in host:
            results.append(("high", "Look-alike characters in the domain (punycode)",
                            "The domain uses non-Latin letters that can imitate a real brand"))

        # 6. Many hyphens or a very deep subdomain chain
        if "xn--" not in ext.domain and ext.domain.count("-") >= 2:
            results.append(("medium", "Several dashes in the domain name",
                            f"{ext.domain} - common in fake 'secure-login-update' style domains"))
        if ext.subdomain.count(".") >= 2:
            results.append(("medium", "Very long subdomain chain",
                            f"{ext.subdomain} - can hide the real domain"))

    # 7. Page content: a password form on a page that claims to be a brand it isn't
    if soup is not None:
        p = urlparse(final_url)
        ext = _extract((p.hostname or "").lower())
        registered = f"{ext.domain}.{ext.suffix}"
        has_pw = soup.find("input", attrs={"type": re.compile("password", re.I)}) is not None
        title = (soup.title.get_text(" ", strip=True) if soup.title else "")[:200]
        brands_title = {b for b in _brands_in(title) if not _is_official(b, registered)}
        if has_pw and brands_title:
            b = sorted(brands_title)[0]
            results.append(("high", f"Password form on a page titled as '{b}', but not on a {b} domain",
                            f"Page title: \"{title}\""))
        elif has_pw:
            for form in soup.find_all("form"):
                action = (form.get("action") or "").lower()
                ah = urlparse(action).hostname or ""
                if ah and _extract(ah).domain != ext.domain:
                    results.append(("high", "Password form sends data to another website",
                                    f"Form action goes to {ah}"))
                    break

    # remove duplicates, keep order
    seen, out = set(), []
    for r in results:
        if r[1] not in seen:
            seen.add(r[1]); out.append(r)
    return out


def checks_level(results):
    """'high' if any high-level check or 2+ medium checks; 'medium' if one medium; else None."""
    highs = sum(r[0] == "high" for r in results)
    meds = sum(r[0] == "medium" for r in results)
    if highs or meds >= 2:
        return "high"
    return "medium" if meds else None
