
import streamlit as st
import numpy as np
import pandas as pd
import skfuzzy as fuzz
from skfuzzy import control as ctrl
from datetime import datetime

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="FluLogic",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 FluLogic")
st.subheader("Fuzzy Logic-Based Symptom Assessment")

st.markdown("""
FluLogic is an educational clinical decision-support prototype
that applies fuzzy logic to evaluate reported flu-like symptom
severity using a rule-based inference system.

**Important:** This application does not diagnose influenza
or calculate the probability that someone has the flu.
""")

st.divider()


# --------------------------------------------------
# 2. FUZZY SYSTEM CONSTRUCTION
# --------------------------------------------------

def build_fuzzy_system():

    # Input variables
    fever = ctrl.Antecedent(
        np.arange(95, 106, 0.1), "fever"
    )

    cough = ctrl.Antecedent(
        np.arange(0, 11, 1), "cough"
    )

    headache = ctrl.Antecedent(
        np.arange(0, 11, 1), "headache"
    )

    sore_throat = ctrl.Antecedent(
        np.arange(0, 11, 1), "sore_throat"
    )

    body_aches = ctrl.Antecedent(
        np.arange(0, 11, 1), "body_aches"
    )

    # Output variable
    assessment = ctrl.Consequent(
        np.arange(0, 101, 1), "assessment"
    )

    # Fever membership functions
    fever["low"] = fuzz.trapmf(
        fever.universe, [95, 95, 97, 99]
    )

    fever["medium"] = fuzz.trimf(
        fever.universe, [97, 99.5, 102]
    )

    fever["high"] = fuzz.trapmf(
        fever.universe, [101, 103, 106, 106]
    )

    # Other symptom membership functions
    symptoms = [
        cough,
        headache,
        sore_throat,
        body_aches
    ]

    for symptom in symptoms:

        symptom["low"] = fuzz.trapmf(
            symptom.universe, [0, 0, 2, 4]
        )

        symptom["medium"] = fuzz.trimf(
            symptom.universe, [2, 5, 8]
        )

        symptom["high"] = fuzz.trapmf(
            symptom.universe, [6, 8, 10, 10]
        )

    # Output membership functions
    assessment["low"] = fuzz.trimf(
        assessment.universe, [0, 0, 40]
    )

    assessment["moderate"] = fuzz.trimf(
        assessment.universe, [25, 50, 75]
    )

    assessment["high"] = fuzz.trimf(
        assessment.universe, [60, 100, 100]
    )

    # --------------------------------------------------
    # 3. FUZZY IF-THEN RULES
    # --------------------------------------------------

    rule_1 = ctrl.Rule(
        fever["low"] &
        cough["low"] &
        headache["low"] &
        sore_throat["low"] &
        body_aches["low"],
        assessment["low"]
    )

    rule_2 = ctrl.Rule(
        fever["high"] |
        cough["high"] |
        headache["high"] |
        sore_throat["high"] |
        body_aches["high"],
        assessment["high"]
    )

    rule_3 = ctrl.Rule(
        fever["medium"] |
        cough["medium"] |
        headache["medium"] |
        sore_throat["medium"] |
        body_aches["medium"],
        assessment["moderate"]
    )

    # Build inference system
    rules = [rule_1, rule_2, rule_3]

    system = ctrl.ControlSystem(rules)

    return system


# --------------------------------------------------
# 4. USER INPUTS
# --------------------------------------------------

st.header("1. Patient Symptom Assessment")

st.write(
    "Enter the reported temperature and symptom severity."
)

col1, col2 = st.columns(2)

with col1:

    temperature = st.slider(
        "Body Temperature (°F)",
        min_value=95.0,
        max_value=105.9,
        value=98.6,
        step=0.1
    )

    cough_value = st.slider(
        "Cough Severity",
        0, 10, 3
    )

    headache_value = st.slider(
        "Headache Severity",
        0, 10, 3
    )

with col2:

    sore_throat_value = st.slider(
        "Sore Throat Severity",
        0, 10, 3
    )

    body_aches_value = st.slider(
        "Body Aches Severity",
        0, 10, 3
    )

st.caption(
    "Symptom severity scale: 0 = None, 10 = Very severe."
)

st.divider()


# --------------------------------------------------
# 5. SAFETY SCREENING
# --------------------------------------------------

st.header("2. Safety Screening")

st.warning(
    "Select any warning signs currently experienced."
)

col3, col4 = st.columns(2)

with col3:

    breathing = st.checkbox(
        "Difficulty breathing"
    )

    chest_pain = st.checkbox(
        "Persistent chest pain or pressure"
    )

with col4:

    confusion = st.checkbox(
        "New confusion"
    )

    severe_weakness = st.checkbox(
        "Severe weakness or inability to stay awake"
    )

warning_signs = [
    breathing,
    chest_pain,
    confusion,
    severe_weakness
]

st.divider()


# --------------------------------------------------
# 6. RUN FUZZY INFERENCE
# --------------------------------------------------

if st.button(
    "Generate Symptom Assessment",
    type="primary",
    use_container_width=True
):

    try:

        # Create a fresh simulation for each assessment
        fuzzy_system = build_fuzzy_system()

        simulation = ctrl.ControlSystemSimulation(
            fuzzy_system
        )

        # Supply input values
        simulation.input["fever"] = temperature
        simulation.input["cough"] = cough_value
        simulation.input["headache"] = headache_value
        simulation.input["sore_throat"] = sore_throat_value
        simulation.input["body_aches"] = body_aches_value

        # Execute inference
        simulation.compute()

        score = float(
            simulation.output["assessment"]
        )

        # Determine output category
        if score < 40:
            category = "Low"

        elif score < 70:
            category = "Moderate"

        else:
            category = "High"

        # --------------------------------------------------
        # 7. RESULTS
        # --------------------------------------------------

        st.header("3. Assessment Results")

        metric_col1, metric_col2 = st.columns(2)

        with metric_col1:

            st.metric(
                "Symptom Assessment Score",
                f"{score:.1f}/100"
            )

        with metric_col2:

            st.metric(
                "Assessment Category",
                category
            )

        st.progress(
            int(np.clip(round(score), 0, 100))
        )

        # --------------------------------------------------
        # 8. SYMPTOM SUMMARY
        # --------------------------------------------------

        st.header("4. Symptom Summary")

        results = pd.DataFrame({
            "Symptom": [
                "Body Temperature",
                "Cough",
                "Headache",
                "Sore Throat",
                "Body Aches"
            ],

            "Reported Value": [
                f"{temperature:.1f} °F",
                f"{cough_value}/10",
                f"{headache_value}/10",
                f"{sore_throat_value}/10",
                f"{body_aches_value}/10"
            ]
        })

        st.dataframe(
            results,
            use_container_width=True,
            hide_index=True
        )

        # --------------------------------------------------
        # 9. SAFETY SCREENING RESULTS
        # --------------------------------------------------

        st.header("5. Safety Screening Results")

        if any(warning_signs):

            st.error(
                "One or more warning signs were selected. "
                "Seek urgent medical evaluation. Call emergency "
                "services for severe or life-threatening symptoms."
            )

        else:

            st.success(
                "No listed warning signs were selected. "
                "Continue monitoring symptoms and seek medical "
                "advice if symptoms worsen or you are concerned."
            )

        # --------------------------------------------------
        # 10. INTERPRETATION
        # --------------------------------------------------

        st.header("6. Assessment Interpretation")

        st.write(
            f"The fuzzy inference system generated a score "
            f"of **{score:.1f}/100**, categorized as "
            f"**{category}**."
        )

        st.info(
            "This score represents the output of the prototype's "
            "preliminary fuzzy rules. It is not a diagnosis, "
            "an influenza probability, or a measure of clinical risk."
        )

        # --------------------------------------------------
        # 11. DOWNLOADABLE REPORT
        # --------------------------------------------------

        st.header("7. Download Assessment Report")

        report = f"""
FLULOGIC SYMPTOM ASSESSMENT REPORT

Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

SYMPTOM INPUTS
-------------------------
Temperature: {temperature:.1f} °F
Cough: {cough_value}/10
Headache: {headache_value}/10
Sore Throat: {sore_throat_value}/10
Body Aches: {body_aches_value}/10

FUZZY ASSESSMENT
-------------------------
Assessment Score: {score:.1f}/100
Assessment Category: {category}

SAFETY SCREENING
-------------------------
Difficulty breathing: {breathing}
Persistent chest pain or pressure: {chest_pain}
New confusion: {confusion}
Severe weakness or inability to stay awake: {severe_weakness}

DISCLAIMER
-------------------------
FluLogic is an educational fuzzy logic prototype.
It is not a medical diagnostic tool and has not been
clinically validated.
"""

        st.download_button(
            label="Download Assessment Report",
            data=report,
            file_name="FluLogic_Assessment_Report.txt",
            mime="text/plain",
            use_container_width=True
        )

    except Exception as error:

        st.error(
            f"Unable to generate assessment: {error}"
        )


# --------------------------------------------------
# 12. APPLICATION FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "FluLogic | Python | Streamlit | scikit-fuzzy | "
    "Mamdani Fuzzy Inference"
)

st.caption(
    "Educational prototype only. Not a substitute "
    "for professional medical evaluation."
)

