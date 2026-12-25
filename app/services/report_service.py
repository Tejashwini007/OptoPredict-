
import csv
import json
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
    KeepTogether,
)


def _safe(value):
    """Convert values into safe printable text."""
    if value is None:
        return "Not available"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.grey)
    canvas.drawString(45, 25, "OptoPredict | Neuronal Response Prediction")
    canvas.drawRightString(
        letter[0] - 45,
        25,
        f"Page {doc.page}"
    )
    canvas.restoreState()


def create_report(path: Path, fmt: str, title: str, models: list):
    path.parent.mkdir(parents=True, exist_ok=True)

    if fmt == "json":
        path.write_text(
            json.dumps(models, indent=4, default=str),
            encoding="utf-8"
        )

    elif fmt == "html":
        rows = ""

        for model in models:
            metrics = model.get("metrics") or {}

            rows += (
                "<tr>"
                f"<td>{escape(_safe(model.get('id')))}</td>"
                f"<td>{escape(_safe(model.get('algorithm')))}</td>"
                f"<td>{escape(_safe(model.get('status')))}</td>"
                f"<td>{escape(json.dumps(metrics, default=str))}</td>"
                "</tr>"
            )

        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="utf-8">
            <title>{escape(title)}</title>
            <style>
                body {{
                    font-family: Arial, sans-serif;
                    margin: 40px;
                    color: #263445;
                }}
                h1 {{ color: #174b76; }}
                table {{
                    border-collapse: collapse;
                    width: 100%;
                }}
                th, td {{
                    border: 1px solid #cccccc;
                    padding: 10px;
                    text-align: left;
                }}
                th {{
                    background: #174b76;
                    color: white;
                }}
            </style>
        </head>
        <body>
            <h1>{escape(title)}</h1>
            <h2>Model Evaluation Summary</h2>
            <table>
                <tr>
                    <th>Model ID</th>
                    <th>Algorithm</th>
                    <th>Status</th>
                    <th>Metrics</th>
                </tr>
                {rows}
            </table>
        </body>
        </html>
        """

        path.write_text(html, encoding="utf-8")

    elif fmt == "csv":
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)

            writer.writerow([
                "model_id",
                "algorithm",
                "status",
                "r2",
                "rmse",
                "mae",
                "cv_r2_mean",
                "cv_r2_std"
            ])

            for model in models:
                metrics = model.get("metrics") or {}

                writer.writerow([
                    model.get("id"),
                    model.get("algorithm"),
                    model.get("status"),
                    metrics.get("r2"),
                    metrics.get("rmse"),
                    metrics.get("mae"),
                    metrics.get("cv_r2_mean"),
                    metrics.get("cv_r2_std")
                ])

    elif fmt == "pdf":

        doc = SimpleDocTemplate(
            str(path),
            pagesize=letter,
            rightMargin=45,
            leftMargin=45,
            topMargin=55,
            bottomMargin=50
        )

        styles = getSampleStyleSheet()

        styles.add(ParagraphStyle(
            name="ReportTitle",
            parent=styles["Title"],
            fontSize=21,
            leading=27,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#174B76"),
            spaceAfter=15
        ))

        styles.add(ParagraphStyle(
            name="SectionHeading",
            parent=styles["Heading2"],
            fontSize=14,
            leading=18,
            textColor=colors.HexColor("#174B76"),
            spaceBefore=15,
            spaceAfter=8
        ))

        styles.add(ParagraphStyle(
            name="SmallText",
            parent=styles["BodyText"],
            fontSize=9,
            leading=13
        ))

        story = []

        # Title section
        story.append(Spacer(1, 0.7 * inch))
        story.append(Paragraph(escape(title), styles["ReportTitle"]))

        story.append(Paragraph(
            "Machine Learning-Based Prediction of "
            "Neuronal Responses to Optogenetic Stimulation",
            styles["Heading3"]
        ))

        story.append(Spacer(1, 15))

        story.append(Paragraph(
            "MODEL EVALUATION REPORT",
            styles["Heading2"]
        ))

        story.append(Paragraph(
            f"Number of models evaluated: {len(models)}",
            styles["BodyText"]
        ))

        story.append(Spacer(1, 20))

        # Model comparison table
        story.append(Paragraph(
            "1. Model Performance Comparison",
            styles["SectionHeading"]
        ))

        table_data = [[
            "Algorithm",
            "R²",
            "RMSE",
            "MAE",
            "CV R²"
        ]]

        for model in models:
            metrics = model.get("metrics") or {}

            table_data.append([
                _safe(model.get("algorithm")),
                _safe(metrics.get("r2")),
                _safe(metrics.get("rmse")),
                _safe(metrics.get("mae")),
                _safe(metrics.get("cv_r2_mean"))
            ])

        comparison_table = Table(
            table_data,
            colWidths=[115, 75, 75, 75, 95],
            repeatRows=1
        )

        comparison_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0),
             colors.HexColor("#174B76")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#EDF3F8")]),
            ("ALIGN", (1, 1), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ]))

        story.append(comparison_table)

        # Individual model details
        story.append(Paragraph(
            "2. Individual Model Results",
            styles["SectionHeading"]
        ))

        for index, model in enumerate(models, start=1):
            metrics = model.get("metrics") or {}

            details = [
                Paragraph(
                    f"{index}. {_safe(model.get('algorithm')).upper()}",
                    styles["Heading3"]
                ),
                Paragraph(
                    f"Model ID: {escape(_safe(model.get('id')))}",
                    styles["SmallText"]
                ),
                Paragraph(
                    f"Status: {escape(_safe(model.get('status')))}",
                    styles["SmallText"]
                ),
                Paragraph(
                    f"Preprocessing run: "
                    f"{escape(_safe(model.get('preprocessing_run_id')))}",
                    styles["SmallText"]
                ),
                Spacer(1, 5)
            ]

            metric_rows = [
                ["Metric", "Value"],
                ["R² Score", _safe(metrics.get("r2"))],
                ["RMSE", _safe(metrics.get("rmse"))],
                ["MAE", _safe(metrics.get("mae"))],
                ["Cross-validation R² mean",
                 _safe(metrics.get("cv_r2_mean"))],
                ["Cross-validation R² std",
                 _safe(metrics.get("cv_r2_std"))],
                ["Training samples", _safe(metrics.get("n_train"))],
                ["Testing samples", _safe(metrics.get("n_test"))],
                ["Total samples", _safe(metrics.get("n_samples"))],
                ["Number of features", _safe(metrics.get("n_features"))],
            ]

            metric_table = Table(
                metric_rows,
                colWidths=[220, 180],
                repeatRows=1
            )

            metric_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0),
                 colors.HexColor("#DCEAF5")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]))

            details.append(metric_table)

            features = metrics.get("features_used")

            if features:
                details.append(Spacer(1, 5))
                details.append(Paragraph(
                    "Features used: " + escape(", ".join(features)),
                    styles["SmallText"]
                ))

            importance = model.get("feature_importances")

            if importance:
                details.append(Spacer(1, 5))
                details.append(Paragraph(
                    "Feature Importance",
                    styles["Heading4"]
                ))

                if isinstance(importance, dict):
                    importance_rows = [["Feature", "Importance"]]

                    for feature, value in importance.items():
                        importance_rows.append([
                            str(feature),
                            _safe(value)
                        ])

                    importance_table = Table(
                        importance_rows,
                        colWidths=[220, 180]
                    )

                    importance_table.setStyle(TableStyle([
                        ("BACKGROUND", (0, 0), (-1, 0),
                         colors.HexColor("#DCEAF5")),
                        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                        ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ]))

                    details.append(importance_table)

            story.append(KeepTogether(details))
            story.append(Spacer(1, 15))

        # Methodology
        story.append(Paragraph(
            "3. Methodology",
            styles["SectionHeading"]
        ))

        story.append(Paragraph(
            "The OptoPredict workflow processes neuronal recording "
            "data and extracts stimulation-related response features. "
            "Machine learning models use available stimulation "
            "parameters to predict neuronal response values. "
            "Model performance is assessed using R², RMSE, MAE "
            "and cross-validation R².",
            styles["BodyText"]
        ))

        # Conclusion based on supplied metrics
        story.append(Paragraph(
            "4. Conclusion",
            styles["SectionHeading"]
        ))

        story.append(Paragraph(
            "The models are compared using their prediction errors "
            "and evaluation scores. Higher R² and lower RMSE and MAE "
            "indicate better test-set performance. Cross-validation "
            "results should also be considered when interpreting "
            "model reliability.",
            styles["BodyText"]
        ))

        story.append(Spacer(1, 12))

        story.append(Paragraph(
            "Research limitation: Model performance should be "
            "interpreted in the context of the available dataset, "
            "number of recordings, neuronal regions and experimental "
            "conditions. These results do not establish generalization "
            "to other neurons or subjects.",
            styles["SmallText"]
        ))

        doc.build(
            story,
            onFirstPage=_footer,
            onLaterPages=_footer
        )

    else:
        raise ValueError("Unsupported report format.")
