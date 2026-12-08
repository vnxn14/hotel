from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class SegmentationProfile:
    title: str
    topic: str
    attributes: tuple[str, ...]
    profile_means: tuple[str, ...]
    recommendation: str
    profile_modes: tuple[str, ...] = ()
    default_clusters: int = 4
    numeric_weight: float = 1.0


SEGMENTS = {
    "booking": SegmentationProfile(
        title="Booking",
        topic="Booking Lead Time, Channel & Cancellation Risk",
        numeric_weight=0.45,
        attributes=(
            "lead_time", "market_segment", "deposit_type", "is_repeated_guest",
            "historical_cancellation_rate",
        ),
        profile_means=(
            "is_repeated_guest", "previous_cancellations", "previous_bookings_not_canceled",
            "stays_in_weekend_nights", "stays_in_week_nights", "weekend_stay_ratio",
            "total_of_special_requests", "adr",
        ),
        recommendation="Compare cancellation rates by lead time, market segment, and deposit type.",
        profile_modes=(
            "market_segment", "distribution_channel", "arrival_date_month", "arrival_season",
            "meal", "reserved_room_type", "country", "hotel", "deposit_type",
        ),
    ),
    "guest": SegmentationProfile(
        title="Guest",
        topic="Travel Party, Stay Patterns & Room-Night Demand",
        numeric_weight=0.28,
        attributes=("party_composition", "total_stay_nights", "weekend_stay_ratio"),
        profile_means=(
            "adults", "children", "babies", "total_guests", "total_stay_nights",
            "has_children", "weekend_stay_ratio", "adr",
        ),
        recommendation="Match room configurations and packages to party composition and stay length.",
        profile_modes=("party_composition", "arrival_season", "hotel", "reserved_room_type"),
    ),
}

NOMINAL_FEATURES = {"has_children", "is_repeated_guest", "arrival_date_month"}

FEATURE_LABELS = {
    "adr": "Average Daily Rate",
    "party_composition": "Party Composition",
    "has_children": "Party Includes Children",
    "booked_within_week": "Booked Within 7 Days",
    "is_repeated_guest": "Repeat Guest",
    "stays_in_week_nights": "Weekday Nights",
    "stays_in_weekend_nights": "Weekend Nights",
    "arrival_date_year": "Arrival Year",
    "arrival_date_month": "Arrival Month",
    "arrival_date_day_of_month": "Arrival Day of Month",
    "previous_bookings_not_canceled": "Previous Successful Bookings",
    "total_of_special_requests": "Special Requests",
}

PROFILE_FORMATS = {
    "Avg adr": ("Average daily rate", ".2f", ""),
    "Avg adults": ("Average adults", ".1f", ""),
    "Avg children": ("Average children", ".1f", ""),
    "Avg babies": ("Average infants", ".1f", ""),
    "Avg total_guests": ("Average party size", ".1f", " guests"),
    "Avg total_stay_nights": ("Average stay", ".1f", " nights"),
    "Avg has_children": ("Bookings with children", ".0%", ""),
    "Infant Party Share": ("Bookings with infants", ".0%", ""),
    "Short Small Party Share": ("One- or two-night stays with up to two adults", ".0%", ""),
    "Avg weekend_stay_ratio": ("Share of nights on weekends", ".0%", ""),
    "Median lead_time": ("Median booking lead time", ".0f", " days"),
    "Avg is_repeated_guest": ("Repeat guest share", ".0%", ""),
    "Avg previous_cancellations": ("Average prior cancellations", ".1f", ""),
    "Avg previous_bookings_not_canceled": ("Average prior successful bookings", ".1f", ""),
    "Avg total_of_special_requests": ("Average special requests", ".1f", ""),
    "Avg stays_in_weekend_nights": ("Average weekend nights", ".1f", ""),
    "Avg stays_in_week_nights": ("Average weekday nights", ".1f", ""),
    "July and August Arrival Share": ("July and August arrivals", ".0%", ""),
    "Cancellation Rate (%)": ("Observed cancellation rate", ".1f", "%"),
}

CLUSTER_RECOMMENDATIONS = {
    "Family Vacations": "Offer family rooms, connected rooms and child-friendly packages.",
    "Family Vacations with Infants": "Offer rooms with space for cribs and infant-friendly amenities.",
    "Extended Stays": "Offer weekly rates and services suited to longer stays.",
    "Extended / Mid-Week Stays": "Test weekly rates and offers for longer weekday stays.",
    "Solo / Couple Short Getaways": "Offer flexible one- or two-night packages for small parties.",
    "Last-Minute Bookings": "Use short-notice availability and quick booking options.",
    "Advance Planners": "Test advance-purchase offers and earlier booking reminders.",
    "Long-Lead Advance Planners": "Plan campaigns for guests who make reservations several months ahead.",
    "Returning / History-Heavy Guests": "Use prior booking history to tailor loyalty and rebooking offers.",
    "Weekend-Heavy Stays": "Time leisure offers and staffing for weekend demand.",
    "Weekday-Heavy Stays": "Test weekday packages and plan staffing around weekday demand.",
}


def feature_label(column: str) -> str:
    return FEATURE_LABELS.get(column, column.replace("_", " ").title())


def cluster_name(row: dict, segment: str) -> str:
    missing = float("nan")
    weekend_share = row.get("Avg weekend_stay_ratio", missing)
    if segment == "guest":
        if row.get("Infant Party Share", missing) >= 0.5:
            return "Family Vacations with Infants"
        if row.get("Avg has_children", missing) >= 0.5:
            return "Family Vacations"
        stay = row.get("Avg total_stay_nights", missing)
        guests = row.get("Avg total_guests", missing)
        if stay >= 7:
            return "Extended / Mid-Week Stays" if weekend_share <= 0.3 else "Extended Stays"
        if row.get("Short Small Party Share", missing) >= 0.5:
            return "Solo / Couple Short Getaways"
        if guests >= 3:
            return "Larger Travel Parties"
        if weekend_share >= 0.5:
            return "Weekend-Heavy Stays"
        if weekend_share <= 0.25:
            return "Weekday-Heavy Stays"
        return "Mixed Party Stays"

    if (
        row.get("Avg is_repeated_guest", missing) >= 0.5
        or row.get("Avg previous_bookings_not_canceled", missing) >= 1
        or row.get("Avg previous_cancellations", missing) >= 1
    ):
        return "Returning / History-Heavy Guests"
    lead = row.get("Median lead_time", missing)
    lead_label = ""
    if 0 <= lead <= 7:
        lead_label = "Last-Minute"
    elif lead > 120:
        lead_label = "Long-Lead"
    elif lead >= 60:
        lead_label = "Advance"
    if row.get("Top market_segment Share (%)", 0) >= 50:
        market = row["Top market_segment"]
        channel_names = {
            "Online TA": "Online OTA Bookings",
            "Offline TA/TO": "Offline Travel Agency / Tour Operator Bookings",
            "Direct": "Direct Bookings",
            "Corporate": "Corporate Bookings",
        }
        if market in channel_names:
            return f"{lead_label} {channel_names[market]}".strip()
    if lead_label:
        return f"{lead_label} Bookings"
    if weekend_share >= 0.5:
        return "Weekend-Heavy Stays"
    if weekend_share <= 0.25:
        return "Weekday-Heavy Stays"
    return "Mixed Booking Patterns"


GUEST_PARTY_NAMES = {
    "With Children": "Parties with Children",
    "Solo Adult": "Solo Adult Stays",
    "Two Adults": "Two-Adult Stays",
    "Three or More Adults": "Adult Group Stays",
}

NUMERIC_CLUSTER_LABELS = {
    "lead_time": ("Shorter Lead Time", "Longer Lead Time"),
    "historical_cancellation_rate": ("Lower Prior Cancellation Rate", "Higher Prior Cancellation Rate"),
    "total_stay_nights": ("Shorter Stays", "Longer Stays"),
    "weekend_stay_ratio": ("Lower Weekend Share", "Higher Weekend Share"),
}

CATEGORICAL_CLUSTER_LABELS = {
    "party_composition": GUEST_PARTY_NAMES,
    "market_segment": {
        "Online TA": "Online Travel Agency Bookings",
        "Offline TA/TO": "Offline Travel Agency Bookings",
        "Direct": "Direct Bookings",
        "Corporate": "Corporate Bookings",
        "Groups": "Group Bookings",
    },
    "deposit_type": {
        "No Deposit": "No Deposit",
        "Non Refund": "Nonrefundable Deposit",
        "Refundable": "Refundable Deposit",
    },
    "is_repeated_guest": {"0": "First-Time Guests", "1": "Repeat Guests"},
    "has_children": {"0": "Parties Without Children", "1": "Parties with Children"},
}


def distinguishing_features(stats, references):
    differences = []
    for column, reference in references.items():
        label = feature_label(column)
        if isinstance(reference, tuple):
            average, deviation = reference
            value = stats.get(f"Avg {column}")
            if pd.notna(value) and deviation > 0 and value != average:
                lower, higher = NUMERIC_CLUSTER_LABELS.get(column, (f"Lower {label}", f"Higher {label}"))
                name = higher if value > average else lower
                detail = f"{label} averages {value:.2f} versus {average:.2f} overall"
                differences.append((abs(value - average) / deviation, name, detail))
        else:
            category = stats.get(f"Top {column}")
            observed = stats.get(f"Top {column} Share (%)")
            overall = reference.get(category, 0)
            if observed is not None and observed > overall:
                detail = f"{label} {category} accounts for {observed:.1f}% versus {overall:.1f}% overall"
                name = CATEGORICAL_CLUSTER_LABELS.get(column, {}).get(category, f"{label} ({category})")
                differences.append(((observed - overall) / 50, name, detail))
    return sorted(differences, key=lambda item: -item[0])[:2]



def profile_table(
    clustered: pd.DataFrame, segment: str, *, attributes: list[str] | tuple[str, ...] = ()
) -> pd.DataFrame:
    segment = segment.lower()
    spec = SEGMENTS[segment]
    references = {}
    for column in attributes:
        if column not in clustered:
            continue
        values = clustered[column]
        if pd.api.types.is_numeric_dtype(values) and column not in NOMINAL_FEATURES:
            references[column] = (values.mean(), values.std(ddof=0))
        else:
            references[column] = 100 * values.astype(str).value_counts() / len(clustered)
    rows = []
    total_nights = 0
    if segment == "guest" and "total_stay_nights" in clustered:
        total_nights = pd.to_numeric(clustered["total_stay_nights"], errors="coerce").sum()
    for cluster_id, group in clustered.groupby("cluster"):
        stats = {}
        for column in spec.profile_means:
            if column in group:
                values = pd.to_numeric(group[column], errors="coerce").astype(float)
                stats[f"Avg {column}"] = round(values.mean(), 4)
        for column in spec.profile_modes:
            if column in group:
                counts = group[column].value_counts()
                if not counts.empty:
                    stats[f"Top {column}"] = str(counts.index[0])
                    stats[f"Top {column} Share (%)"] = round(100 * counts.iloc[0] / len(group), 2)
        if segment == "guest" and "babies" in group:
            infants = pd.to_numeric(group["babies"], errors="coerce").dropna()
            stats["Infant Party Share"] = infants.gt(0).mean()
        if segment == "guest" and {"total_guests", "total_stay_nights", "has_children"}.issubset(group.columns):
            parties = group[["total_guests", "total_stay_nights", "has_children"]].apply(pd.to_numeric, errors="coerce")
            parties = parties.dropna()
            short_visits = parties["total_stay_nights"].between(1, 2)
            small_adult_parties = parties["total_guests"].between(1, 2) & parties["has_children"].eq(0)
            stats["Short Small Party Share"] = (short_visits & small_adult_parties).mean()
        if segment == "booking" and "lead_time" in group:
            lead_times = pd.to_numeric(group["lead_time"], errors="coerce").astype(float)
            stats["Median lead_time"] = lead_times.median()
        if segment == "booking" and "arrival_month_num" in group:
            months = pd.to_numeric(group["arrival_month_num"], errors="coerce").dropna()
            stats["July and August Arrival Share"] = months.isin([7, 8]).mean()
        if "is_canceled" in group:
            outcomes = pd.to_numeric(group["is_canceled"], errors="coerce").astype(float)
            known = outcomes[outcomes.isin([0, 1])]
            stats["Cancellation Rate (%)"] = round(100 * known.mean(), 2)
            if segment == "booking":
                stats["Known Outcomes"] = len(known)
                stats["Canceled Bookings"] = int(known.sum())
        if segment == "guest" and "total_stay_nights" in group:
            nights = pd.to_numeric(group["total_stay_nights"], errors="coerce").sum(min_count=1)
            stats["Booked Room Nights"] = nights
            stats["Room-Night Share (%)"] = round(100 * nights / total_nights, 2) if total_nights > 0 else float("nan")

        for column in attributes:
            if column not in group:
                continue
            if pd.api.types.is_numeric_dtype(group[column]) and column not in NOMINAL_FEATURES:
                stats.setdefault(f"Avg {column}", round(group[column].mean(), 4) if group[column].notna().any() else float("nan"))
            else:
                counts = group[column].value_counts()
                if not counts.empty:
                    stats[f"Top {column}"] = str(counts.index[0])
                    stats[f"Top {column} Share (%)"] = round(100 * counts.iloc[0] / len(group), 2)
        differences = distinguishing_features(stats, references)
        name = " · ".join(item[1] for item in differences)
        if not name:
            name = f"Mixed {spec.title} Patterns" if attributes else cluster_name(stats, segment)
        rows.append({
            "Cluster": int(cluster_id),
            "Cluster Name": name,
            "Bookings": len(group),
            "Share (%)": round(100 * len(group) / len(clustered), 2),
            "Selected Attributes": ", ".join(attributes),
            "Distinguishing Characteristics": " · ".join(item[2] for item in differences),
            **stats,
        })
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class ClusterSuggestionContext:
    overall_adr: float | None = None
    least_booked_season: str | None = None
    least_booked_season_share: float | None = None


def cluster_suggestion_context(bookings: pd.DataFrame) -> ClusterSuggestionContext:
    """Summarize the cleaned booking population used for the cluster profiles."""
    overall_adr = None
    if "adr" in bookings:
        average = pd.to_numeric(bookings["adr"], errors="coerce").mean()
        if pd.notna(average):
            overall_adr = float(average)

    if "arrival_season" in bookings:
        seasons = bookings["arrival_season"]
        counts = seasons[seasons.isin(("Spring", "Summer", "Autumn", "Winter"))].value_counts()
        counts = counts[counts > 0]
        if len(counts) > 1:
            lowest = counts[counts == counts.min()]
            if len(lowest) == 1:
                return ClusterSuggestionContext(
                    overall_adr, str(lowest.index[0]), 100 * int(lowest.iloc[0]) / len(bookings)
                )

    return ClusterSuggestionContext(overall_adr=overall_adr)


def explain_cluster(
    row: pd.Series, segment: str, *, context: ClusterSuggestionContext | None = None
) -> tuple[str, str]:
    segment = segment.lower()
    spec = SEGMENTS[segment]
    context = context or ClusterSuggestionContext()
    facts = []
    for column, (label, number_format, suffix) in PROFILE_FORMATS.items():
        value = row.get(column)
        if pd.notna(value):
            facts.append(f"{label} {value:{number_format}}{suffix}")
    for column in spec.profile_modes:
        value = row.get(f"Top {column}")
        share = row.get(f"Top {column} Share (%)")
        if pd.notna(value):
            detail = f"Top {feature_label(column).lower()} {value}"
            if pd.notna(share):
                detail += f" ({share:.1f}%)"
            facts.append(detail)

    selected = set(str(row.get("Selected Attributes", "")).split(", "))
    lead = row.get("Median lead_time") if "lead_time" in selected else None
    season = row.get("Top arrival_season") if "arrival_season" in selected else None
    season_share = row.get("Top arrival_season Share (%)")
    month = row.get("Top arrival_date_month")
    month_share = row.get("Top arrival_date_month Share (%)")
    has_arrival_month = pd.notna(month) and month != "Unknown"

    opportunity = None
    note = None
    actions = []
    if (
        segment == "booking" and pd.notna(season) and season == context.least_booked_season
        and pd.notna(season_share) and season_share >= 50
        and context.least_booked_season_share is not None
    ):
        opportunity = (
            f"{season} has the smallest arrival share in the cleaned dataset "
            f"({context.least_booked_season_share:.2f}% of bookings)."
        )
        if has_arrival_month and pd.notna(month_share):
            opportunity += f" {month} is this cluster's most common arrival month ({month_share:.1f}%)."
        target = f"{month} stays" if has_arrival_month else f"{season.lower()} stays"
        campaign = f"Test a 10% early-booking offer for {target}."
        if pd.notna(lead) and lead > 0:
            campaign += f" Start outreach around the observed {lead:.0f}-day booking window."
        actions.append(f"{campaign} Track booking conversion, ADR and cancellations.")
        note = "The 10% discount is a suggested campaign test value."
    elif pd.notna(lead) and lead >= 0:
        if lead >= 60:
            follow_up = "Schedule campaign messages early and promote advance-purchase packages."
        elif lead <= 7:
            follow_up = "Use short-notice offers and keep mobile booking easy."
        else:
            follow_up = "Time campaign messages around the typical booking window."
        actions.append(f"Guests have a median lead time of {lead:.0f} days. {follow_up}")
    elif pd.notna(season) and season != "Unknown":
        actions.append(f"Plan promotions and staffing for {season.lower()} arrivals.")

    party = row.get("Top party_composition") if "party_composition" in selected else None
    if pd.notna(party):
        party_actions = {
            "With Children": "Offer family rooms, adjoining rooms and child-friendly packages.",
            "Solo Adult": "Test single-guest packages with flexible arrival or checkout.",
            "Two Adults": "Test two-adult packages with optional room upgrades or late checkout.",
            "Three or More Adults": "Offer adjacent rooms and group booking options.",
        }
        if party in party_actions:
            actions.append(party_actions[party])

    stay = row.get("Avg total_stay_nights") if "total_stay_nights" in selected else None
    if pd.notna(stay):
        if stay >= 7:
            actions.append(f"Test weekly rates for stays averaging {stay:.1f} nights.")
        elif not actions:
            actions.append(f"Test packages for stays of around {stay:.1f} nights.")

    adr = row.get("Avg adr") if "adr" in selected else None
    if pd.notna(adr):
        baseline = context.overall_adr
        if baseline is not None and adr != baseline:
            price = f"This cluster averages {adr:.2f} per night versus {baseline:.2f} across cleaned bookings."
            if adr < baseline:
                actions.append(f"{price} Test value-added bundles and optional upgrades.")
            else:
                actions.append(f"{price} Promote premium add-ons and room upgrades.")
        else:
            actions.append(f"Test room upgrades or value-added bundles around the observed ADR of {adr:.2f}.")

    if not actions:
        name = str(row.get("Cluster Name")).split(" · ", maxsplit=1)[0]
        actions.append(CLUSTER_RECOMMENDATIONS.get(name, spec.recommendation))
    panel = []
    if opportunity:
        panel.append(f"**Opportunity**\n\n{opportunity}")
    panel.append("**Staff actions**\n\n" + "\n".join(f"- {action}" for action in actions))
    if note:
        panel.append(f"**Note**\n\n{note}")
    return " \u00b7 ".join(facts), "\n\n".join(panel)
