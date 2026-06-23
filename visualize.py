"""
visualize.py — Word Embeddings Visualization using PCA + Plotly
"""

import numpy as np
from sklearn.decomposition import PCA
import plotly.express as px
import pandas as pd
import os

from drill import load_glove, cosine_similarity


def visualize_embeddings(embeddings, query_words, threshold=0.75):
    """Visualize words with cosine similarity above threshold for each query word."""

    results = []

    for query in query_words:
        if query not in embeddings:
            print(f"'{query}' not found in embeddings")
            continue

        query_vec = embeddings[query]

        # Add the query word itself
        results.append({"word": query, "group": query, "similarity": 1.0})

        # Find all words above the threshold
        for word, vec in embeddings.items():
            if word == query:
                continue
            sim = cosine_similarity(query_vec, vec)
            if sim >= threshold:
                results.append({"word": word, "group": query, "similarity": round(sim, 4)})

    print(f"Total words found: {len(results)}")

    # Extract vectors
    words = [r["word"] for r in results]
    vectors = np.array([embeddings[w] for w in words])

    # PCA
    pca = PCA(n_components=2)
    reduced = pca.fit_transform(vectors)

    explained = pca.explained_variance_ratio_
    print(f"PC1: {explained[0]*100:.1f}%  |  PC2: {explained[1]*100:.1f}%  |  Total: {sum(explained)*100:.1f}%")

    # DataFrame
    df = pd.DataFrame({
        "x": reduced[:, 0],
        "y": reduced[:, 1],
        "word": words,
        "group": [r["group"] for r in results],
        "similarity": [r["similarity"] for r in results]
    })

    # Plot — remove axis labels (will be added as annotations inside)
    fig = px.scatter(
        df,
        x="x",
        y="y",
        color="group",
        hover_name="word",
        hover_data={"similarity": True, "x": False, "y": False},
        title=None,
        labels={"x": "", "y": ""},
        text="word",
        opacity=0.7,
        width=1400,
        height=900
    )

    fig.update_traces(
        marker=dict(size=10),
        textposition="middle right",
        hoverlabel=dict(
            font_size=16,
            namelength=-1
        )
    )

    # Calculate data ranges for the Fit All button
    x_min, x_max = df["x"].min(), df["x"].max()
    y_min, y_max = df["y"].min(), df["y"].max()
    x_pad = (x_max - x_min) * 0.1
    y_pad = (y_max - y_min) * 0.1

    fig.update_layout(
        hovermode="closest",
        margin=dict(l=80, r=150, t=40, b=80),
        updatemenus=[
            dict(
                type="buttons",
                showactive=False,
                buttons=[
                    dict(
                        label="🔍 Fit All",
                        method="relayout",
                        args=[{
                            "xaxis.range[0]": x_min - x_pad,
                            "xaxis.range[1]": x_max + x_pad,
                            "yaxis.range[0]": y_min - y_pad,
                            "yaxis.range[1]": y_max + y_pad,
                        }]
                    )
                ],
                x=0.99,
                y=0.99,
                xanchor="right",
                yanchor="top"
            )
        ]
    )

    # Title annotation inside the plot
    fig.add_annotation(
        text=f"Words with cosine similarity ≥ {threshold} to: {', '.join(query_words)}",
        xref="paper", yref="paper",
        x=0.5, y=0.98,
        showarrow=False,
        font=dict(size=14, color="black"),
        xanchor="center",
        yanchor="top",
        bgcolor="rgba(255,255,255,0.7)",
        bordercolor="gray",
        borderwidth=1
    )

    # PC1 label (bottom center inside plot)
    fig.add_annotation(
        text=f"PC1 ({explained[0]*100:.1f}%)",
        xref="paper", yref="paper",
        x=0.5, y=0.02,
        showarrow=False,
        font=dict(size=12, color="gray"),
        xanchor="center",
        yanchor="bottom"
    )

    # PC2 label (left center inside plot, rotated)
    fig.add_annotation(
        text=f"PC2 ({explained[1]*100:.1f}%)",
        xref="paper", yref="paper",
        x=0.01, y=0.5,
        showarrow=False,
        font=dict(size=12, color="gray"),
        xanchor="left",
        yanchor="middle",
        textangle=-90
    )

    # Save as PNG image
    image_path = "embeddings.png"
    fig.write_image(image_path, width=1400, height=900, scale=2)
    print(f"🖼️ Image saved: {os.path.abspath(image_path)}")

    # Generate HTML and inject Fit Page button manually
    html_content = fig.to_html(full_html=True, include_plotlyjs=True)

    fit_page_js = """
    <script>
        window.onload = function() {
            var btn = document.createElement("button");
            btn.innerHTML = "⛶ Fit Page";
            btn.style.position = "fixed";
            btn.style.bottom = "20px";
            btn.style.right = "20px";
            btn.style.zIndex = "9999";
            btn.style.padding = "8px 16px";
            btn.style.fontSize = "14px";
            btn.style.cursor = "pointer";
            btn.style.backgroundColor = "#4a90d9";
            btn.style.color = "white";
            btn.style.border = "none";
            btn.style.borderRadius = "6px";
            btn.style.boxShadow = "0 2px 6px rgba(0,0,0,0.3)";
            btn.onclick = function() {
                var gd = document.querySelector(".plotly-graph-div");
                Plotly.relayout(gd, {
                    width: window.innerWidth,
                    height: window.innerHeight
                });
            };
            document.body.appendChild(btn);
        };
    </script>
    """

    html_content = html_content.replace("</body>", fit_page_js + "</body>")

    output_path = "embeddings.html"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    print(f"✅ Saved! Open the file: {os.path.abspath(output_path)}")


if __name__ == "__main__":
    print("Loading GloVe embeddings...")
    glove = load_glove("data/glove_50k_50d.txt")
    print(f"Loaded {len(glove)} words")

    visualize_embeddings(glove, query_words=["king", "queen", "banana"], threshold=0.75)