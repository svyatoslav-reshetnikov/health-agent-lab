FAKE_LABS = {
    "user_123": {
        "glucose": {
            "value": 5.1,
            "unit": "mmol/L",
        },
        "hemoglobin": {
            "value": 148,
            "unit": "g/L",
        },
    },
    "user_999": {
        "glucose": {
            "value": 4.8,
            "unit": "mmol/L",
        },
    },
}


def get_lab_results(authenticated_user_id: str) -> dict:
    return FAKE_LABS.get(
        authenticated_user_id,
        {"error": "Lab results not found"},
    )