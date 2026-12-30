from app.security.pii import redact_sensitive_text


def test_redacts_email_phone_payment_card_and_labelled_identifier():
    text = (
        "Email jane@example.com, phone +1 (415) 555-2671, "
        "card 4111 1111 1111 1111, customer id: CUST-10345"
    )
    redacted, counts = redact_sensitive_text(text)
    assert "jane@example.com" not in redacted
    assert "415" not in redacted
    assert "4111" not in redacted
    assert "CUST-10345" not in redacted
    assert counts == {"emails": 1, "payment_cards": 1, "phones": 1, "labelled_ids": 1}


def test_does_not_redact_unlabelled_numbers_or_invalid_card_checksum():
    text = "Invoice 20261230 has a reference 4111 1111 1111 1112."
    redacted, counts = redact_sensitive_text(text)
    assert "20261230" in redacted
    assert "4111 1111 1111 1112" in redacted
    assert sum(counts.values()) == 0


def test_redacts_indian_mobile_number():
    redacted, counts = redact_sensitive_text("Call +91 9876543210 for details.")
    assert "9876543210" not in redacted
    assert counts["phones"] == 1
