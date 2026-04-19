import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.manifold import TSNE


COLOR_MAP = {0: '#636EFA', 1: '#EF553B', 2: '#00CC96', 3: '#AB63FA'}


def reduce_tsne(embeddings, n_components=2, random_state=42, perplexity=10):
    tsne = TSNE(n_components=n_components, random_state=random_state, perplexity=perplexity)
    return tsne.fit_transform(embeddings)


def build_comparison_figure(tsne_results, labels, experiment_configs):
    """
    tsne_results: list of 2D arrays, one per experiment
    experiment_configs: list of dicts with 'name' and 'description'
    """
    unique_labels = np.unique(labels)
    node_colors = [COLOR_MAP.get(l, '#999999') for l in labels]
    node_names = [f'Node {i} (Community {labels[i]})' for i in range(len(labels))]
    subplot_titles = tuple(cfg['description'] for cfg in experiment_configs)

    fig = make_subplots(
        rows=1, cols=len(tsne_results),
        subplot_titles=subplot_titles,
        horizontal_spacing=0.08
    )

    for col_idx, (tsne_2d, cfg) in enumerate(zip(tsne_results, experiment_configs), start=1):
        fig.add_trace(
            go.Scatter(
                x=tsne_2d[:, 0],
                y=tsne_2d[:, 1],
                mode='markers+text',
                marker=dict(size=14, color=node_colors,
                            line=dict(width=1.5, color='white'), opacity=0.9),
                text=[str(i) for i in range(len(labels))],
                textposition='top center',
                textfont=dict(size=8),
                hovertext=node_names,
                hoverinfo='text',
                showlegend=False,
                name=cfg['name']
            ),
            row=1, col=col_idx
        )
        fig.update_xaxes(title_text='t-SNE Dim 1', row=1, col=col_idx)
        fig.update_yaxes(title_text='t-SNE Dim 2', row=1, col=col_idx)

    for label_val in sorted(unique_labels):
        fig.add_trace(
            go.Scatter(
                x=[None], y=[None],
                mode='markers',
                marker=dict(size=12, color=COLOR_MAP.get(label_val, '#999')),
                name=f'Community {label_val}',
                showlegend=True
            )
        )

    fig.update_layout(
        title=dict(text='Node2Vec + t-SNE: Parameter Comparison (p, q)', font=dict(size=18)),
        height=600,
        width=1100,
        template='plotly_white',
        legend=dict(title='Community', font=dict(size=12))
    )
    return fig
