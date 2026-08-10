"""Name disambiguation for the digital invigilation system.

Resolves a student's name into an unambiguous display label when another
active student shares the same first name.
"""


def disambiguate_for_alert(student_name, active_names):
    """Resolve student_name against the list of currently active names.

    Args:
        student_name: full name of the student the alert is about.
        active_names: full names of all currently active students
            (including student_name itself).

    Returns:
        dict with:
            display_name (str): unambiguous label for this student.
            is_ambiguous (bool): True if another active student shares
                the first name.
            note (str): plain-language flag for faculty, or "" if
                unambiguous.
    """
    name = (student_name or '').strip()
    first_name = name.split()[0].lower() if name else ''

    others = [
        other for other in active_names
        if other != student_name
        and other and other.strip()
        and other.strip().split()[0].lower() == first_name
    ]

    is_ambiguous = bool(first_name) and len(others) > 0

    if is_ambiguous:
        note = (
            f"Multiple students named {name.split()[0]} active "
            f"— this is {name}."
        )
    else:
        note = ""

    return {
        'display_name': name,
        'is_ambiguous': is_ambiguous,
        'note': note,
    }
