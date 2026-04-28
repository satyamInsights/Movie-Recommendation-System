import requests
import streamlit as st
from typing import Optional, Dict

# =============================
# CONFIG
# =============================
# Use ONE at a time
API_BASE = "https://movie-rec-466x.onrender.com"
# API_BASE = "http://127.0.0.1:8000"

TMDB_IMG = "https://image.tmdb.org/t/p/w500"

st.set_page_config(page_title="Movie Recommender", page_icon="", layout="wide")

# =============================
# STYLES
# =============================
st.markdown(
    """
<style>
.block-container { padding-top: 1rem; padding-bottom: 2rem; max-width: 1400px; }
.small-muted { color:#6b7280; font-size: 0.92rem; }
.movie-title { font-size: 0.9rem; line-height: 1.15rem; height: 2.3rem; overflow: hidden; }
.card { border: 1px solid rgba(0,0,0,0.08); border-radius: 16px; padding: 14px; background: rgba(255,255,255,0.7); }
</style>
""",
    unsafe_allow_html=True,
)

# =============================
# STATE
# =============================
if "view" not in st.session_state:
    st.session_state.view = "home"

if "selected_tmdb_id" not in st.session_state:
    st.session_state.selected_tmdb_id = None

# Query params sync
qp_view = st.query_params.get("view")
qp_id = st.query_params.get("id")

if qp_view in ("home", "details"):
    st.session_state.view = qp_view

if qp_id:
    try:
        st.session_state.selected_tmdb_id = int(qp_id)
        st.session_state.view = "details"
    except Exception:
        pass


def goto_home():
    st.session_state.view = "home"
    st.query_params.update({"view": "home"})
    st.query_params.pop("id", None)
    st.rerun()


def goto_details(tmdb_id: int):
    st.session_state.view = "details"
    st.session_state.selected_tmdb_id = int(tmdb_id)
    st.query_params.update({"view": "details", "id": str(tmdb_id)})
    st.rerun()


# =============================
# API
# =============================
@st.cache_data(ttl=30)
def api_get_json(path: str, params: Optional[Dict] = None):
    try:
        r = requests.get(f"{API_BASE}{path}", params=params, timeout=25)
        if r.status_code >= 400:
            return None, f"HTTP {r.status_code}: {r.text[:200]}"
        return r.json(), None
    except Exception as e:
        return None, str(e)


# =============================
# GRID
# =============================
def poster_grid(cards, cols=6, key_prefix="grid"):
    if not cards:
        st.info("No movies to show.")
        return

    rows = (len(cards) + cols - 1) // cols
    idx = 0

    for r in range(rows):
        colset = st.columns(cols)
        for c in range(cols):
            if idx >= len(cards):
                break

            m = cards[idx]
            idx += 1

            tmdb_id = m.get("tmdb_id")
            title = m.get("title", "Untitled")
            poster = m.get("poster_url")

            with colset[c]:
                if poster:
                    st.image(poster, use_container_width=True)
                else:
                    st.write("No poster")

                if st.button("Open", key=f"{key_prefix}_{tmdb_id}_{r}_{c}"):
                    if tmdb_id:
                        goto_details(tmdb_id)

                st.markdown(
                    f"<div class='movie-title'>{title}</div>",
                    unsafe_allow_html=True,
                )


# =============================
# PARSER
# =============================
def parse_tmdb_search_to_cards(data, keyword: str, limit: int = 24):
    keyword_l = keyword.lower()

    raw_items = []

    if isinstance(data, dict) and "results" in data:
        for m in data["results"]:
            if m.get("id") and m.get("title"):
                raw_items.append({
                    "tmdb_id": m["id"],
                    "title": m["title"],
                    "poster_url": f"{TMDB_IMG}{m['poster_path']}" if m.get("poster_path") else None,
                    "release_date": m.get("release_date", "")
                })

    elif isinstance(data, list):
        for m in data:
            if m.get("tmdb_id") and m.get("title"):
                raw_items.append(m)

    matched = [x for x in raw_items if keyword_l in x["title"].lower()]
    final_list = matched if matched else raw_items

    suggestions = []
    for x in final_list[:10]:
        year = (x.get("release_date") or "")[:4]
        label = f"{x['title']} ({year})" if year else x["title"]
        suggestions.append((label, x["tmdb_id"]))

    cards = final_list[:limit]

    return suggestions, cards


# =============================
# SIDEBAR
# =============================
with st.sidebar:
    st.markdown("## 🎬 Menu")

    if st.button("🏠 Home"):
        goto_home()

    st.markdown("---")

    home_category = st.selectbox(
        "Category",
        ["trending", "popular", "top_rated", "now_playing", "upcoming"],
    )

    grid_cols = st.slider("Columns", 4, 8, 6)


# =============================
# HEADER
# =============================
st.title("🎬 Movie Recommender")
st.divider()


# =============================
# HOME
# =============================
if st.session_state.view == "home":

    typed = st.text_input("Search movie", placeholder="avenger, batman...")

    if typed.strip():
        if len(typed.strip()) < 2:
            st.warning("Type at least 2 characters")
            st.stop()

        with st.spinner("Searching..."):
            data, err = api_get_json("/tmdb/search", {"query": typed})

        if err:
            st.error(err)
            st.stop()

        suggestions, cards = parse_tmdb_search_to_cards(data, typed)

        if suggestions:
            labels = ["Select movie"] + [s[0] for s in suggestions]
            selected = st.selectbox("Suggestions", labels)

            if selected != "Select movie":
                mapping = {s[0]: s[1] for s in suggestions}
                goto_details(mapping[selected])

        st.subheader("Results")
        poster_grid(cards, cols=grid_cols)  
        st.stop()

    # Home feed
    st.subheader(home_category.title())

    with st.spinner("Loading movies..."):
        data, err = api_get_json("/home", {"category": home_category, "limit": 24})

    if err:
        st.error(err)
        st.stop()

    poster_grid(data, cols=grid_cols)


# =============================
# DETAILS
# =============================
elif st.session_state.view == "details":

    tmdb_id = st.session_state.selected_tmdb_id

    if not tmdb_id:
        st.warning("No movie selected")
        if st.button("Back"):
            goto_home()
        st.stop()

    if st.button("← Back"):
        goto_home()

    with st.spinner("Loading details..."):
        data, err = api_get_json(f"/movie/id/{tmdb_id}")

    if err:
        st.error(err)
        st.stop()

    col1, col2 = st.columns([1, 2])

    with col1:
        if data.get("poster_url"):
            st.image(data["poster_url"], use_container_width=True)

    with col2:
        st.title(data.get("title", ""))
        st.write(data.get("overview", ""))

    st.divider()
    st.subheader("Recommendations")

    title = data.get("title")

    if title:
        bundle, err = api_get_json("/movie/search", {"query": title})

        if not err and bundle:
            poster_grid(bundle.get("genre_recommendations", []), cols=grid_cols)
        else:
            st.warning("No recommendations found")
    else:
        st.warning("No title available")                                                            #  Streamlit run ./app.py