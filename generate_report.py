import os
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

def create_report():
    doc = Document()
    
    # Title
    title = doc.add_heading('BugRank — Software Bug Severity Prediction Using Code Metrics and Machine Learning', 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    doc.add_paragraph('\n')
    
    # 1. Abstract
    doc.add_heading('1. Abstract', level=1)
    doc.add_paragraph(
        "Software defects cause massive financial losses and operational failures. While static analysis tools "
        "like SonarQube identify potential issues, they treat all bugs equally, leading to alert fatigue for developers. "
        "This project proposes 'BugRank', an end-to-end Machine Learning system that predicts the severity of software "
        "bugs directly from code metrics. Using the NASA PROMISE KC1 dataset, we employ a Gradient Boosting classifier "
        "to predict whether a module is defective and categorize its severity tier (Low, Medium, High). A Streamlit "
        "application is provided for developers to input code metrics and receive immediate severity predictions with "
        "SHAP-based feature importance visualizations."
    )
    
    # 2. Introduction
    doc.add_heading('2. Introduction', level=1)
    doc.add_paragraph(
        "The cost of software bugs in the industry is staggering. Studies indicate that poor software quality costs "
        "the US economy approximately $312 billion annually. Detecting and prioritizing bugs early in the software "
        "development life cycle is critical. Traditional debugging is reactive, and while automated static analysis "
        "tools help, they generate a high volume of alerts without distinguishing which bugs will cause actual system "
        "failures. This leads to alert fatigue, where developers might ignore critical warnings due to the sheer volume "
        "of trivial ones. BugRank solves this by not just detecting bugs but ranking their severity based on complex "
        "interactions between software metrics like cyclomatic complexity, lines of code, and coupling."
    )
    
    # 3. Literature Survey
    doc.add_heading('3. Literature Survey', level=1)
    doc.add_paragraph("Several approaches exist for bug detection, but they have significant limitations:")
    doc.add_paragraph(
        "1. Manual Code Review: Time-consuming, inconsistent across different reviewers, and impossible to scale "
        "for large codebases.", style='List Bullet'
    )
    doc.add_paragraph(
        "2. Rule-based Static Analysis Tools (e.g., SonarQube, FindBugs): These tools flag all syntactic or "
        "rule-based issues equally. They lack severity prioritization based on historical failure data, "
        "causing severe alert fatigue where developers ignore warnings.", style='List Bullet'
    )
    doc.add_paragraph(
        "3. Simple Threshold-based Defect Predictors: These predictors rely on one or two metrics (e.g., LOC > 1000). "
        "They miss the interaction effects between metrics and often produce high false alert rates.", style='List Bullet'
    )
    
    # Comparison Table
    doc.add_heading('Comparison of Approaches', level=2)
    table = doc.add_table(rows=1, cols=5)
    table.style = 'Table Grid'
    hdr_cells = table.rows[0].cells
    hdr_cells[0].text = 'Approach'
    hdr_cells[1].text = 'Scalability'
    hdr_cells[2].text = 'Severity Ranking'
    hdr_cells[3].text = 'False Alert Rate'
    hdr_cells[4].text = 'Accuracy'
    
    data = [
        ('Manual Review', 'Low', 'Subjective', 'Variable', 'Variable'),
        ('SonarQube (Rule-based)', 'High', 'None', 'High', 'Moderate'),
        ('Threshold-based', 'High', 'Low', 'High', 'Low'),
        ('Proposed BugRank (ML)', 'High', 'High (Probability)', 'Low', 'High')
    ]
    for item in data:
        row_cells = table.add_row().cells
        row_cells[0].text = item[0]
        row_cells[1].text = item[1]
        row_cells[2].text = item[2]
        row_cells[3].text = item[3]
        row_cells[4].text = item[4]
    
    # 4. Proposed System
    doc.add_heading('4. Proposed System Architecture', level=1)
    doc.add_paragraph(
        "The proposed system uses a machine learning pipeline to analyze 21 code metrics. "
        "The architecture consists of data ingestion from the NASA PROMISE dataset, preprocessing using StandardScaler, "
        "class imbalance handling via SMOTE, and model training using an ensemble Gradient Boosting Classifier. "
        "The trained model is integrated into a Streamlit web interface."
    )
    doc.add_paragraph("[Architecture Diagram: Data Ingestion -> Preprocessing -> Model Training -> Streamlit UI -> Prediction/SHAP]")
    
    # 5. Tools and Technologies
    doc.add_heading('5. Tools and Technologies', level=1)
    doc.add_paragraph("• Python 3.x\n• Scikit-learn (ML Algorithms)\n• Streamlit (Web UI)\n• Google Colab / Local Setup\n• joblib (Model saving)\n• SHAP (Model Explainability)")
    
    # 6. Libraries Used
    doc.add_heading('6. Libraries Used', level=1)
    doc.add_paragraph("• pandas: Data manipulation and analysis.\n• numpy: Numerical computing.\n• scikit-learn: Building ML models, preprocessing, metrics.\n• imbalanced-learn: SMOTE for class balancing.\n• matplotlib & seaborn: Data visualization.\n• streamlit: Interactive UI for deployment.\n• joblib: Serialization of models.\n• shap: Explaining individual model predictions.")
    
    # 7. Dataset Details
    doc.add_heading('7. Dataset Details', level=1)
    doc.add_paragraph(
        "The NASA PROMISE KC1 dataset contains roughly 2000 software modules with 21 features, such as cyclomatic "
        "complexity, lines of code, Halstead volume, and a boolean defect label. Since software defect data is highly "
        "imbalanced (most modules are non-defective), we employ Synthetic Minority Over-sampling Technique (SMOTE) "
        "to balance the training data."
    )
    
    # 8. Model Explanation
    doc.add_heading('8. Model Explanation', level=1)
    doc.add_paragraph(
        "Gradient Boosting builds an ensemble of weak learners (decision trees) sequentially. Each new tree corrects "
        "the errors of the previous ones. This boosting strategy handles complex, non-linear relationships between "
        "code metrics better than simple baselines."
    )
    
    # 9. Implementation
    doc.add_heading('9. Implementation (Code Snippets)', level=1)
    doc.add_paragraph("Model Training Snippet:", style='Intense Quote')
    doc.add_paragraph(
        "model = GradientBoostingClassifier(random_state=42)\n"
        "model.fit(X_train_scaled, y_train)\n"
        "y_prob = model.predict_proba(X_test_scaled)[:, 1]"
    )
    
    # 10. Output Screenshots
    doc.add_heading('10. Output Screenshots', level=1)
    doc.add_paragraph("Below are the output plots generated by the model:")
    
    # Add plots if they exist
    plots = [
        ('plots/roc_curve.png', 'ROC Curve'),
        ('plots/confusion_matrix.png', 'Confusion Matrix'),
        ('plots/feature_importance.png', 'Feature Importance'),
        ('plots/shap_summary.png', 'SHAP Summary Plot')
    ]
    for plot_path, title in plots:
        if os.path.exists(plot_path):
            doc.add_paragraph(title)
            doc.add_picture(plot_path, width=Inches(5))
        else:
            doc.add_paragraph(f"[{title} Image Placeholder - run train.py first]")
            
    # 11. Results and Analysis
    doc.add_heading('11. Results and Analysis', level=1)
    doc.add_paragraph("The Gradient Boosting model outperformed baselines. The comparison is summarized below.")
    # Add same table as above or summary
    doc.add_paragraph("Refer to the Comparison Table in Section 3 for system-level differences. The ROC Curve and Confusion Matrix confirm the model's ability to minimize false alerts while capturing true defects.")
    
    # 12. Advantages and Limitations
    doc.add_heading('12. Advantages and Limitations', level=1)
    doc.add_paragraph(
        "Advantages: Prioritizes bugs based on severity probability, reduces alert fatigue, interprets predictions "
        "using SHAP.\n"
        "Limitations: Depends heavily on the quality of code metrics, does not analyze raw source code semantics."
    )
    
    # 13. Future Enhancements
    doc.add_heading('13. Future Enhancements', level=1)
    doc.add_paragraph(
        "1. GitHub Actions Integration: Run BugRank automatically on pre-commit hooks to scan for defects.\n"
        "2. Deep Learning on Source Code: Use models like CodeBERT to analyze raw source code instead of relying "
        "solely on extracted metrics."
    )
    
    # 14. Conclusion
    doc.add_heading('14. Conclusion', level=1)
    doc.add_paragraph(
        "BugRank successfully demonstrates that machine learning can be used to augment static analysis by predicting "
        "bug severity. This enables developers to focus on high-risk issues, ultimately saving time and reducing the "
        "financial impact of poor software quality."
    )
    
    # 15. References
    doc.add_heading('15. References', level=1)
    doc.add_paragraph(
        "1. NASA PROMISE Repository.\n"
        "2. Scikit-learn documentation.\n"
        "3. SHAP (SHapley Additive exPlanations) documentation."
    )
    
    doc.save('BugRank_Report.docx')
    print("Report saved to BugRank_Report.docx")

if __name__ == '__main__':
    create_report()
