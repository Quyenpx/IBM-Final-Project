import pandas as pd
import plotly.express as px
from dash import Dash, Input, Output, dcc, html


DATA_URL = (
    "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/"
    "IBM-DS0321EN-SkillsNetwork/datasets/spacex_launch_dash.csv"
)


def load_data():
    """Tai du lieu Dash tu file cuc bo neu co, neu khong thi dung URL cua IBM."""
    try:
        return pd.read_csv("spacex_launch_dash.csv")
    except FileNotFoundError:
        return pd.read_csv(DATA_URL)


spacex_df = load_data()
min_payload = int(spacex_df["Payload Mass (kg)"].min())
max_payload = int(spacex_df["Payload Mass (kg)"].max())
launch_sites = sorted(spacex_df["Launch Site"].unique())

app = Dash(__name__)
server = app.server

app.layout = html.Div(
    children=[
        html.H1(
            "SpaceX Launch Records Dashboard",
            style={"textAlign": "center", "color": "#243746", "fontSize": 32},
        ),
        html.Div(
            children=[
                html.Label("Launch site"),
                dcc.Dropdown(
                    id="site-dropdown",
                    options=[{"label": "All Sites", "value": "ALL"}]
                    + [{"label": site, "value": site} for site in launch_sites],
                    value="ALL",
                    clearable=False,
                    searchable=True,
                ),
            ],
            style={"maxWidth": "900px", "margin": "0 auto 24px"},
        ),
        html.Div(
            children=[
                html.Label("Payload range (kg)"),
                dcc.RangeSlider(
                    id="payload-slider",
                    min=0,
                    max=10000,
                    step=1000,
                    value=[min_payload, max_payload],
                    marks={i: f"{i}" for i in range(0, 10001, 2500)},
                    tooltip={"placement": "bottom", "always_visible": False},
                ),
            ],
            style={"maxWidth": "900px", "margin": "0 auto 32px"},
        ),
        html.Div(
            children=[
                dcc.Graph(id="success-pie-chart"),
                dcc.Graph(id="success-payload-scatter-chart"),
            ],
            style={
                "display": "grid",
                "gridTemplateColumns": "repeat(auto-fit, minmax(360px, 1fr))",
                "gap": "24px",
                "maxWidth": "1200px",
                "margin": "0 auto",
            },
        ),
    ],
    style={"fontFamily": "Arial, sans-serif", "padding": "24px", "background": "#f6f8fa"},
)


@app.callback(
    Output("success-pie-chart", "figure"),
    Input("site-dropdown", "value"),
)
def update_pie_chart(selected_site):
    if selected_site == "ALL":
        success_df = spacex_df[spacex_df["class"] == 1]
        fig = px.pie(
            success_df,
            names="Launch Site",
            title="Successful launches by site",
        )
    else:
        filtered_df = spacex_df[spacex_df["Launch Site"] == selected_site]
        fig = px.pie(
            filtered_df,
            names="class",
            title=f"Launch outcome for {selected_site}",
            hole=0.35,
        )
        fig.update_traces(
            labels=["Failure", "Success"],
            textinfo="label+percent+value",
        )
    return fig


@app.callback(
    Output("success-payload-scatter-chart", "figure"),
    Input("site-dropdown", "value"),
    Input("payload-slider", "value"),
)
def update_scatter_chart(selected_site, payload_range):
    low, high = payload_range
    filtered_df = spacex_df[
        (spacex_df["Payload Mass (kg)"] >= low)
        & (spacex_df["Payload Mass (kg)"] <= high)
    ]
    if selected_site != "ALL":
        filtered_df = filtered_df[filtered_df["Launch Site"] == selected_site]

    fig = px.scatter(
        filtered_df,
        x="Payload Mass (kg)",
        y="class",
        color="Booster Version Category",
        hover_data=["Launch Site"],
        title="Payload mass versus launch outcome",
        labels={"class": "Launch outcome (0 = failure, 1 = success)"},
    )
    fig.update_yaxes(dtick=1)
    return fig


if __name__ == "__main__":
    app.run_server(debug=True)
