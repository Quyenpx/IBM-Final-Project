import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import landscape, letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from sklearn import preprocessing
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


ROOT = Path(__file__).resolve().parents[1]
ASSET_DIR = ROOT / "report_assets"
ASSET_DIR.mkdir(exist_ok=True)

GITHUB_URL = os.environ.get(
    "GITHUB_URL", "https://github.com/Quyenpx/IBM-Final-Project"
)

URL_PART2 = (
    "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/"
    "IBM-DS0321EN-SkillsNetwork/datasets/dataset_part_2.csv"
)
URL_PART3 = (
    "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/"
    "IBM-DS0321EN-SkillsNetwork/datasets/dataset_part_3.csv"
)
URL_SQL = (
    "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/"
    "IBM-DS0321EN-SkillsNetwork/labs/module_2/data/Spacex.csv"
)
URL_DASH = (
    "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/"
    "IBM-DS0321EN-SkillsNetwork/datasets/spacex_launch_dash.csv"
)


def load_csv(url, local_name):
    """Tai dataset va luu ban sao cuc bo de dashboard/notebook co the dung lai."""
    local_path = ROOT / local_name
    df = pd.read_csv(url)
    df.to_csv(local_path, index=False)
    return df


def save_chart(path):
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def build_charts(data, model_scores, best_model_name, best_yhat, y_test):
    # Bieu do ty le thanh cong theo quy dao.
    orbit_success = data.groupby("Orbit")["Class"].mean().sort_values(ascending=False)
    plt.figure(figsize=(8, 4.5))
    orbit_success.plot(kind="bar", color="#2f6f8f")
    plt.ylabel("Success rate")
    plt.xlabel("Orbit")
    plt.title("Success rate by orbit")
    save_chart(ASSET_DIR / "orbit_success.png")

    # Bieu do xu huong theo nam.
    yearly = data.assign(Year=pd.to_datetime(data["Date"]).dt.year)
    yearly_success = yearly.groupby("Year")["Class"].mean()
    plt.figure(figsize=(8, 4.5))
    yearly_success.plot(marker="o", color="#7a3e9d")
    plt.ylabel("Success rate")
    plt.xlabel("Year")
    plt.title("Yearly launch success trend")
    save_chart(ASSET_DIR / "yearly_success.png")

    # Bieu do payload va ket qua phong.
    plt.figure(figsize=(8, 4.5))
    for value, label, color in [(0, "Failure", "#c43c35"), (1, "Success", "#2f7d32")]:
        subset = data[data["Class"] == value]
        plt.scatter(
            subset["PayloadMass"],
            subset["FlightNumber"],
            label=label,
            alpha=0.75,
            color=color,
        )
    plt.ylabel("Flight number")
    plt.xlabel("Payload mass (kg)")
    plt.title("Payload mass and launch outcome")
    plt.legend()
    save_chart(ASSET_DIR / "payload_scatter.png")

    # Bieu do accuracy mo hinh.
    plt.figure(figsize=(8, 4.5))
    pd.Series(model_scores).sort_values(ascending=False).plot(kind="bar", color="#4f6d7a")
    plt.ylim(0, 1.05)
    plt.ylabel("Test accuracy")
    plt.title("Model comparison")
    save_chart(ASSET_DIR / "model_scores.png")

    # Confusion matrix cua mo hinh tot nhat.
    matrix = confusion_matrix(y_test, best_yhat)
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix, display_labels=["Failure", "Success"]
    )
    display.plot(cmap="Blues", values_format="d")
    plt.title(f"Confusion matrix - {best_model_name}")
    save_chart(ASSET_DIR / "confusion_matrix.png")


def train_models(data, features):
    y = data["Class"].to_numpy()
    x = preprocessing.StandardScaler().fit_transform(features)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=2
    )

    models = {
        "Logistic Regression": GridSearchCV(
            LogisticRegression(max_iter=1000),
            {"C": [0.01, 0.1, 1], "penalty": ["l2"], "solver": ["lbfgs"]},
            cv=10,
        ),
        "Support Vector Machine": GridSearchCV(
            SVC(),
            {
                "kernel": ("linear", "rbf", "poly", "sigmoid"),
                "C": [0.001, 0.01, 0.1, 1, 10],
                "gamma": [0.001, 0.01, 0.1, 1, 10],
            },
            cv=10,
        ),
        "Decision Tree": GridSearchCV(
            DecisionTreeClassifier(random_state=2),
            {
                "criterion": ["gini", "entropy"],
                "splitter": ["best", "random"],
                "max_depth": [2 * n for n in range(1, 10)],
                "max_features": [None, "sqrt"],
                "min_samples_leaf": [1, 2, 4],
                "min_samples_split": [2, 5, 10],
            },
            cv=10,
        ),
        "K Nearest Neighbors": GridSearchCV(
            KNeighborsClassifier(),
            {
                "n_neighbors": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                "algorithm": ["auto", "ball_tree", "kd_tree", "brute"],
                "p": [1, 2],
            },
            cv=10,
        ),
    }

    fitted = {}
    scores = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        fitted[name] = model
        scores[name] = model.score(x_test, y_test)

    best_name = max(scores, key=scores.get)
    best_yhat = fitted[best_name].predict(x_test)
    return scores, best_name, best_yhat, y_test


def paragraph(text, style):
    return Paragraph(text, style)


def bullet_list(items, style):
    content = []
    for item in items:
        content.append(Paragraph(f"- {item}", style))
        content.append(Spacer(1, 0.06 * inch))
    return content


def add_slide(story, title, body_items=None, image_path=None, table_data=None):
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "SlideTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        fontSize=24,
        leading=28,
        textColor=colors.HexColor("#243746"),
    )
    body_style = ParagraphStyle(
        "SlideBody",
        parent=styles["BodyText"],
        fontSize=13,
        leading=17,
        spaceAfter=6,
    )
    story.append(paragraph(title, title_style))
    story.append(Spacer(1, 0.15 * inch))
    if body_items:
        story.extend(bullet_list(body_items, body_style))
    if table_data:
        table = Table(table_data, hAlign="CENTER")
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#243746")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("FONTSIZE", (0, 0), (-1, -1), 10),
                ]
            )
        )
        story.append(Spacer(1, 0.15 * inch))
        story.append(table)
    if image_path:
        story.append(Spacer(1, 0.1 * inch))
        story.append(Image(str(image_path), width=7.5 * inch, height=4.2 * inch))
    story.append(PageBreak())


def build_pdf(data, sql_data, model_scores, best_model_name):
    pdf_path = ROOT / "Data Science Capstone Project Report.pdf"
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=landscape(letter),
        rightMargin=0.55 * inch,
        leftMargin=0.55 * inch,
        topMargin=0.45 * inch,
        bottomMargin=0.45 * inch,
    )
    story = []

    total_launches = len(data)
    success_rate = data["Class"].mean()
    top_orbit = data.groupby("Orbit")["Class"].mean().idxmax()
    top_model_score = model_scores[best_model_name]

    sql_summary = [
        ["Metric", "Value"],
        ["Unique launch sites", str(sql_data["Launch_Site"].nunique())],
        [
            "NASA CRS payload mass",
            f"{sql_data.loc[sql_data['Customer'] == 'NASA (CRS)', 'PAYLOAD_MASS__KG_'].sum():,.0f} kg",
        ],
        [
            "Average payload F9 v1.1",
            f"{sql_data.loc[sql_data['Booster_Version'] == 'F9 v1.1', 'PAYLOAD_MASS__KG_'].mean():,.0f} kg",
        ],
        [
            "First ground pad success",
            sql_data.loc[
                sql_data["Landing_Outcome"] == "Success (ground pad)", "Date"
            ].min(),
        ],
    ]

    model_table = [["Model", "Test accuracy"]] + [
        [name, f"{score:.3f}"]
        for name, score in sorted(
            model_scores.items(), key=lambda item: item[1], reverse=True
        )
    ]

    add_slide(
        story,
        "Data Science Capstone Project Report",
        [
            "Project: SpaceX Falcon 9 first-stage landing prediction.",
            f"GitHub URL: {GITHUB_URL}",
            "Final PDF prepared for IBM Data Science Capstone peer review.",
        ],
    )
    add_slide(
        story,
        "Executive Summary",
        [
            f"Analyzed {total_launches} Falcon 9 launch records with API, web scraping, SQL, visualization, Folium, Dash, and machine learning workflows.",
            f"Overall landing success rate in the prepared dataset is {success_rate:.1%}.",
            f"Highest observed orbit success rate is associated with {top_orbit}.",
            f"Best predictive model in this run: {best_model_name} with test accuracy {top_model_score:.3f}.",
        ],
    )
    add_slide(
        story,
        "Introduction",
        [
            "SpaceX reduces launch cost by reusing the Falcon 9 first stage.",
            "The business problem is to predict whether the first stage will land successfully.",
            "A reliable prediction helps estimate launch cost and supports competitive bidding decisions.",
            f"GitHub URL: {GITHUB_URL}",
        ],
    )
    add_slide(
        story,
        "Data Collection - SpaceX API",
        [
            "Used HTTP GET requests against SpaceX API and the IBM static JSON dataset.",
            "Parsed JSON response with pandas json_normalize.",
            "Expanded rocket, payload, launchpad, and core identifiers through helper API calls.",
            "Output notebook: jupyter-labs-spacex-data-collection-api-v2.ipynb.",
            f"GitHub URL: {GITHUB_URL}",
        ],
    )
    add_slide(
        story,
        "Data Collection - Web Scraping",
        [
            "Requested the archived Wikipedia Falcon 9 and Falcon Heavy launch page.",
            "Parsed HTML tables with BeautifulSoup.",
            "Extracted launch date, booster, launch site, payload, orbit, customer, outcome, and landing result.",
            "Output notebook: jupyter-labs-webscraping.ipynb.",
            f"GitHub URL: {GITHUB_URL}",
        ],
    )
    add_slide(
        story,
        "Data Wrangling Methodology",
        [
            "Filtered records to Falcon 9 launches and reset flight numbering.",
            "Replaced missing PayloadMass values with the column mean.",
            "Created binary Class label: 1 for successful landing outcomes and 0 for unsuccessful outcomes.",
            "Prepared categorical and numeric features for modeling.",
            f"GitHub URL: {GITHUB_URL}",
        ],
    )
    add_slide(
        story,
        "EDA with Data Visualization",
        [
            "Used scatter plots to inspect FlightNumber, PayloadMass, LaunchSite, Orbit, and Class.",
            "Used bar chart to summarize success rate by Orbit.",
            "Used line chart to summarize yearly launch success trend.",
            f"GitHub URL: {GITHUB_URL}",
        ],
        image_path=ASSET_DIR / "payload_scatter.png",
    )
    add_slide(
        story,
        "EDA Visualization Results",
        [
            "Later flight numbers generally show stronger success outcomes.",
            "Payload mass and orbit type both affect observed landing results.",
            "Yearly success trend improves as SpaceX gains launch and landing experience.",
        ],
        image_path=ASSET_DIR / "yearly_success.png",
    )
    add_slide(
        story,
        "Success Rate by Orbit",
        [
            "Orbit-level aggregation identifies mission profiles with stronger landing success.",
            "This feature is useful for both exploratory analysis and downstream prediction.",
        ],
        image_path=ASSET_DIR / "orbit_success.png",
    )
    add_slide(
        story,
        "EDA with SQL",
        [
            "Executed SQL tasks on SQLite table SPACEXTABLE.",
            "Covered unique launch sites, payload aggregates, landing outcomes, booster rankings, and time analysis.",
            f"GitHub URL: {GITHUB_URL}",
        ],
        table_data=sql_summary,
    )
    add_slide(
        story,
        "Interactive Visual Analytics",
        [
            "Folium map marks launch sites, launch outcomes, and proximity to coastline, railway, highway, and city points.",
            "Plotly Dash app provides launch site dropdown, payload range slider, success pie chart, and payload-outcome scatter chart.",
            "Files: lab-jupyter-launch-site-location-v2.ipynb and spacex_dash_app.py.",
            f"GitHub URL: {GITHUB_URL}",
        ],
    )
    add_slide(
        story,
        "Folium Map Results",
        [
            "Launch sites are near coastlines, supporting launch safety and recovery logistics.",
            "Sites are also close to transportation infrastructure such as highways and railways.",
            "Marker clusters distinguish successful and failed launch records.",
        ],
    )
    add_slide(
        story,
        "Plotly Dash Results",
        [
            "Pie chart compares successful launches across all sites or success/failure split for a selected site.",
            "Scatter chart shows Payload Mass versus launch outcome and colors records by booster category.",
            "Payload range slider supports focused investigation of lighter and heavier missions.",
        ],
    )
    add_slide(
        story,
        "Predictive Analysis",
        [
            "Standardized feature matrix and split data with test_size=0.2, random_state=2.",
            "Compared Logistic Regression, Support Vector Machine, Decision Tree, and K Nearest Neighbors.",
            "Used GridSearchCV with 10-fold cross-validation for hyperparameter selection.",
            f"Best model: {best_model_name}.",
        ],
        image_path=ASSET_DIR / "model_scores.png",
        table_data=model_table,
    )
    add_slide(
        story,
        "Confusion Matrix and Conclusion",
        [
            "The selected model separates successful and unsuccessful landings on the held-out test set.",
            "Key drivers include launch history, payload mass, orbit, launch site, and booster-related features.",
            "Future improvements should add newer launch records, weather, mission profile, and booster refurbishment details.",
            f"GitHub URL: {GITHUB_URL}",
        ],
        image_path=ASSET_DIR / "confusion_matrix.png",
    )

    if story and isinstance(story[-1], PageBreak):
        story.pop()
    doc.build(story)
    return pdf_path


def main():
    data = load_csv(URL_PART2, "dataset_part_2.csv")
    features = load_csv(URL_PART3, "dataset_part_3.csv")
    sql_data = load_csv(URL_SQL, "Spacex.csv")
    load_csv(URL_DASH, "spacex_launch_dash.csv")

    model_scores, best_model_name, best_yhat, y_test = train_models(data, features)
    build_charts(data, model_scores, best_model_name, best_yhat, y_test)
    pdf_path = build_pdf(data, sql_data, model_scores, best_model_name)
    print(f"Created {pdf_path}")
    print(f"GitHub URL used in report: {GITHUB_URL}")


if __name__ == "__main__":
    main()
