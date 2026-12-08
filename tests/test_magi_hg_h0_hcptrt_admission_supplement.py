from experiments.magi_hg_round.h0_hcptrt_admission_supplement import date_field_classes


def test_time_of_day_is_not_a_date_and_does_not_escape_into_the_result():
    values = date_field_classes({"AcquisitionTime": "17:21:19.100"})
    assert values["acquisition_time_is_time_of_day"]
    assert not values["acquisition_date_field_present"]
    assert not values["acquisition_datetime_field_present"]
    assert not values["complete_iso_datetime_present"]
    assert all(type(v) is bool for v in values.values())


def test_presence_without_a_complete_date_and_time_is_distinguished_from_iso():
    assert not date_field_classes({"AcquisitionDate": "1700-01-01", "AcquisitionDateTime": "n/a"})["complete_iso_datetime_present"]
    values = date_field_classes({"AcquisitionDateTime": "1700-01-01T00:00:00Z"})
    assert values["complete_iso_datetime_present"] and values["acquisition_datetime_field_present"]
    assert not values["acquisition_time_is_time_of_day"]
