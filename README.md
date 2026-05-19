# IBM Data Science Capstone - SpaceX Falcon 9 Landing Prediction

Du an phan tich du lieu SpaceX Falcon 9 de du doan kha nang ha canh thanh cong cua tang day ten lua. Thu muc nay gom day du notebook thu thap du lieu, lam sach du lieu, phan tich truc quan, SQL, Folium, dashboard Plotly Dash va machine learning.

## Tep chinh

- `jupyter-labs-spacex-data-collection-api-v2.ipynb`: thu thap du lieu tu SpaceX API.
- `jupyter-labs-webscraping.ipynb`: web scraping bang BeautifulSoup.
- `labs-jupyter-spacex-Data wrangling-v2.ipynb`: lam sach du lieu va tao nhan `Class`.
- `jupyter-labs-eda-dataviz-v2.ipynb`: phan tich truc quan voi Matplotlib va Seaborn.
- `jupyter-labs-eda-sql-coursera_sqllite.ipynb`: phan tich bang SQL tren SQLite.
- `lab-jupyter-launch-site-location-v2.ipynb`: phan tich vi tri phong bang Folium.
- `SpaceX-Machine-Learning-Prediction-Part-5-v1.ipynb`: huan luyen va so sanh cac mo hinh du doan.
- `spacex_dash_app.py`: ung dung Plotly Dash tuong tac.
- `Data Science Capstone Project Report.pdf`: bao cao PDF cuoi cung de nop.

## Cai dat

```bash
pip install -r requirements.txt
```

## Chay dashboard

```bash
python spacex_dash_app.py
```

Sau do mo dia chi:

```text
http://127.0.0.1:8050
```

## Tao lai bao cao PDF

```bash
python scripts/build_report.py
```

Neu muon chen GitHub URL that vao PDF, chay:

```bash
set GITHUB_URL=https://github.com/<username>/<repository>
python scripts/build_report.py
```

## Ghi chu nop bai

Truoc khi nop, can thay `https://github.com/<username>/<repository>` bang URL GitHub that trong PDF neu chua cap nhat bien moi truong `GITHUB_URL`.
