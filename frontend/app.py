"""
Simple Streamlit frontend for the AI Photo Management Platform.

This is a thin UI over the FastAPI backend — every action here is just
an HTTP call to the same REST API documented in the Postman collection.
It exists to make the platform demoable (uploads, search, clusters,
duplicates) without needing curl/Postman for a walkthrough video.
"""
import os

import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

st.set_page_config(page_title="AI Photo Management", layout="wide")
st.title("📸 AI Photo Management Platform")

tab_upload, tab_gallery, tab_search, tab_people, tab_duplicates = st.tabs(
    ["Upload", "Gallery", "Search", "People", "Duplicates"]
)


def _thumb_url(photo_id: int) -> str:
    return f"{API_BASE_URL}/api/v1/photos/{photo_id}/thumbnail"


# ---------------------------------------------------------------- Upload
with tab_upload:
    st.subheader("Upload a photo")
    uploaded_files = st.file_uploader(
        "Choose one or more images",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("Ingest"):
        for uploaded_file in uploaded_files:
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
            try:
                response = requests.post(f"{API_BASE_URL}/api/v1/photos/upload", files=files, timeout=60)
                response.raise_for_status()
                result = response.json()
                status = result["status"]
                if status == "duplicate":
                    st.warning(f"{uploaded_file.name}: flagged as duplicate of photo #{result['duplicate_of']}")
                else:
                    st.success(
                        f"{uploaded_file.name}: indexed (photo #{result['photo_id']}, "
                        f"{result.get('faces_found', 0)} face(s) found)"
                    )
            except requests.RequestException as e:
                st.error(f"{uploaded_file.name}: failed — {e}")

# ---------------------------------------------------------------- Gallery
with tab_gallery:
    st.subheader("Library")
    col1, col2 = st.columns([1, 3])
    with col1:
        exclude_dupes = st.checkbox("Hide duplicates", value=True)
        limit = st.slider("Photos to show", 5, 100, 24)

    try:
        response = requests.get(
            f"{API_BASE_URL}/api/v1/photos",
            params={"limit": limit, "exclude_duplicates": exclude_dupes},
            timeout=30,
        )
        response.raise_for_status()
        photos = response.json()

        if not photos:
            st.info("No photos indexed yet — upload some in the Upload tab.")
        else:
            cols = st.columns(4)
            for i, photo in enumerate(photos):
                with cols[i % 4]:
                    st.image(_thumb_url(photo["id"]), caption=f"#{photo['id']} · {photo['filename']}")
    except requests.RequestException as e:
        st.error(f"Couldn't reach the API: {e}")

# ---------------------------------------------------------------- Search
with tab_search:
    st.subheader("Natural-language search")
    query = st.text_input("Describe what you're looking for", placeholder="a dog running on the beach")
    top_k = st.slider("Results", 1, 30, 10)

    if query:
        try:
            response = requests.get(
                f"{API_BASE_URL}/api/v1/search", params={"q": query, "top_k": top_k}, timeout=30
            )
            response.raise_for_status()
            results = response.json()

            if not results:
                st.info("No matches yet — index some photos first.")
            else:
                cols = st.columns(4)
                for i, hit in enumerate(results):
                    with cols[i % 4]:
                        st.image(_thumb_url(hit["photo_id"]), caption=f"score {hit['score']:.2f}")
        except requests.RequestException as e:
            st.error(f"Search failed: {e}")

# ---------------------------------------------------------------- People
with tab_people:
    st.subheader("Detected people (face clusters)")
    try:
        response = requests.get(f"{API_BASE_URL}/api/v1/clusters", timeout=30)
        response.raise_for_status()
        clusters = response.json()

        if not clusters:
            st.info("No face clusters yet — upload photos containing faces.")
        else:
            for cluster in clusters:
                st.markdown(f"**Person cluster #{cluster['cluster_id']}** — {cluster['photo_count']} photo(s)")
                cols = st.columns(5)
                for i, photo_id in enumerate(cluster["sample_photo_ids"]):
                    with cols[i % 5]:
                        st.image(_thumb_url(photo_id), caption=f"#{photo_id}")
    except requests.RequestException as e:
        st.error(f"Couldn't reach the API: {e}")

# ---------------------------------------------------------------- Duplicates
with tab_duplicates:
    st.subheader("Flagged duplicates")
    try:
        response = requests.get(f"{API_BASE_URL}/api/v1/duplicates", timeout=30)
        response.raise_for_status()
        duplicates = response.json()

        if not duplicates:
            st.info("No duplicates flagged.")
        else:
            for photo in duplicates:
                col1, col2 = st.columns([1, 3])
                with col1:
                    st.image(_thumb_url(photo["id"]))
                with col2:
                    st.write(f"**#{photo['id']}** ({photo['filename']}) — duplicate of #{photo['duplicate_of_id']}")
    except requests.RequestException as e:
        st.error(f"Couldn't reach the API: {e}")
