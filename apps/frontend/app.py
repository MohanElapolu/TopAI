"""Streamlit frontend for TopAI."""

import base64
import os
from io import BytesIO

import matplotlib.pyplot as plt
import requests
import streamlit as st
from PIL import Image

from load_visualization import plot_loading_conditions

API_URL = os.getenv(
    "TOPAI_API_URL",
    "http://127.0.0.1:8000",
)

st.set_page_config(
    page_title="TopAI",
    page_icon="🧠",
    layout="wide",
)

st.title("TopAI — Generative Topology Optimization")

st.write(
    "Generate structural topology designs using "
    "a trained Conditional Variational Autoencoder."
)

st.sidebar.header("Loading Conditions")

boundary = st.sidebar.selectbox(
    "Loading Boundary",
    options=["Right", "Top", "Bottom"],
)

position = st.sidebar.slider(
    "Position Along Boundary",
    min_value=0,
    max_value=60,
    value=30,
)

if boundary == "Right":
    load_x = 60
    load_y = position

elif boundary == "Top":
    load_x = position
    load_y = 60

else:
    load_x = position
    load_y = 0

st.sidebar.write(f"Load Position: ({load_x}, {load_y})")

force_angle = st.sidebar.slider(
    "Force Angle (degrees)",
    min_value=-180,
    max_value=180,
    value=-90,
)

num_samples = st.sidebar.slider(
    "Number of Designs",
    min_value=1,
    max_value=10,
    value=3,
)

seed = st.sidebar.number_input(
    "Random Seed",
    min_value=0,
    value=42,
)

st.subheader("Applied Loading Conditions")

fig = plot_loading_conditions(
    load_x=load_x,
    load_y=load_y,
    force_angle_deg=force_angle,
)

left, right = st.columns([1, 2])

with left:
    st.pyplot(fig, width="stretch")

plt.close(fig)


if st.button("Generate Topologies", type="primary"):
    payload = {
        "load_x": load_x,
        "load_y": load_y,
        "force_angle_deg": force_angle,
        "num_samples": num_samples,
        "seed": seed,
    }

    try:
        with st.spinner("Generating topologies..."):
            response = requests.post(
                f"{API_URL}/api/v1/generate",
                json=payload,
                timeout=120,
            )

            if response.status_code != 200:
                st.error(f"API returned status: {response.status_code}")
                st.json(response.json())
                st.stop()

            data = response.json()

        st.success("Topologies generated successfully!")

        with right:
            columns = st.columns(min(num_samples, 4))

            for i, encoded in enumerate(data["images_base64"]):
                image_bytes = base64.b64decode(encoded)
                image = Image.open(BytesIO(image_bytes))

                with columns[i % len(columns)]:
                    st.image(
                        image,
                        caption=f"Design {i + 1}",
                        width=150,
                    )

    except requests.RequestException as exc:
        st.error(f"API request failed: {exc}")
