"""Integration checks against the running Section 12 application."""

from streamlit.testing.v1 import AppTest
import requests


def check():
    a = AppTest.from_file("airline_app.py", default_timeout=240).run()

    def clean():
        assert not a.exception and not a.error and not a.warning, (
            a.exception,
            a.error,
            a.warning,
        )

    clean()
    assert len(a.session_state.live[1]["sentences"]) == 4
    for page in a.radio[0].options[1:]:
        a.radio[0].set_value(page).run()
        clean()
        if page == "Batch prediction":
            a.checkbox[0].check().run()
            a.button[0].click().run()
            clean()
            df = a.dataframe[-1].value
            assert df.id.tolist() == ["001", "002", "003"]
            assert df.iq_status.tolist() == ["ok", "blank", "ok"]
        elif page == "Airline comparison":
            assert len(a.get("plotly_chart")) == 3
            a.multiselect[0].select("Singapore Airlines").run()
            clean()
            assert len(a.dataframe[0].value) == 1
        elif page == "Aspect sentiment":
            a.button[0].click().run()
            clean()
            assert {"Cabin crew", "Seat comfort", "Delays & punctuality"} <= {
                x["aspect"] for x in a.session_state.mentions[1]
            }
        elif page == "Model insights":
            a.button[0].click().run()
            clean()
            assert a.session_state.explanation[1]["method"] == "Integrated Gradients"
        print(page, "passed")
    for path, payload in [
        ("predict", {"text": " "}),
        ("batch", {"texts": ["a"] * 65}),
        ("explain", {"text": "a " * 61}),
    ]:
        assert (
            requests.post(
                "http://127.0.0.1:8120/" + path, json=payload, timeout=10
            ).status_code
            == 422
        )


if __name__ == "__main__":
    check()
