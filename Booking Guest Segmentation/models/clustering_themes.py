from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class SegmentationProfile:
    title: str
    attributes: tuple[str, ...]
    profile_means: tuple[str, ...]
    recommendation: str
    profile_modes: tuple[str, ...] = ()
    default_clusters: int = 4
    numeric_weight: float = 1.0


SEGMENTS = {
    "booking": SegmentationProfile(
        title="Booking",
        numeric_weight=0.45,
        attributes=(
            "lead_time", "adr", "arrival_season",
        ),
        profile_means=(
            "is_repeated_guest", "previous_cancellations", "previous_bookings_not_canceled",
            "stays_in_weekend_nights", "stays_in_week_nights", "weekend_stay_ratio",
            "total_of_special_requests", "adr",
        ),
        recommendation="Use arrival season, booking lead time and room rates to plan offers.",
        profile_modes=(
            "market_segment", "distribution_channel", "arrival_date_month", "arrival_season",
            "meal", "reserved_room_type", "country", "hotel",
        ),
    ),
    "guest": SegmentationProfile(
        title="Guest",
        numeric_weight=0.28,
        attributes=("total_stay_nights", "adr", "party_composition"),
        profile_means=(
            "adults", "children", "babies", "total_guests", "total_stay_nights",
            "has_children", "weekend_stay_ratio", "adr",
        ),
        recommendation="Match room configurations and packages to party composition and stay length.",
        profile_modes=("party_composition",),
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
    "Peak Summer Arrivals": "Align summer staffing and packages with the arrival pattern.",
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
    if 0 <= lead <= 7:
        return "Last-Minute Bookings"
    if lead > 120:
        return "Long-Lead Advance Planners"
    if lead >= 60:
        return "Advance Planners"
    if row.get("July and August Arrival Share", missing) >= 0.5:
        return "Peak Summer Arrivals"
    if row.get("Top market_segment Share (%)", 0) >= 50:
        market = row["Top market_segment"]
        channel_names = {
            "Online TA": "Online OTA Bookings",
            "Offline TA/TO": "Offline Travel Agency / Tour Operator Bookings",
            "Direct": "Direct Bookings",
            "Corporate": "Corporate Bookings",
        }
        if market in channel_names:
            return channel_names[market]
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


def profile_table(
    clustered: pd.DataFrame, segment: str, *, attributes: list[str] | tuple[str, ...] = ()
) -> pd.DataFrame:
    segment = segment.lower()
    spec = SEGMENTS[segment]
    rows = []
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

        for column in attributes:
            if column not in group:
                continue
            if pd.api.types.is_numeric_dtype(group[column]) and column not in NOMINAL_FEATURES:
                stats.setdefault(f"Avg {column}", round(float(group[column].mean()), 4))
            else:
                counts = group[column].value_counts()
                if not counts.empty:
                    stats[f"Top {column}"] = str(counts.index[0])
                    stats[f"Top {column} Share (%)"] = round(100 * counts.iloc[0] / len(group), 2)
        name = cluster_name(stats, segment)
        season = stats.get("Top arrival_season")
        if (
            segment == "booking" and "arrival_season" in attributes
            and season in {"Spring", "Summer", "Autumn", "Winter"}
            and stats.get("Top arrival_season Share (%)", 0) >= 90
        ):
            name = f"{season} Bookings"
        party = stats.get("Top party_composition")
        if (
            segment == "guest" and "party_composition" in attributes
            and party in GUEST_PARTY_NAMES and stats.get("Top party_composition Share (%)", 0) >= 90
        ):
            name = GUEST_PARTY_NAMES[party]
        rows.append({
            "Cluster": int(cluster_id),
            "Cluster Name": name,
            "Bookings": len(group),
            "Share (%)": round(100 * len(group) / len(clustered), 2),
            "Selected Attributes": ", ".join(attributes),
            **stats,
        })
    return pd.DataFrame(rows)


def explain_cluster(row: pd.Series, segment: str) -> tuple[str, str]:
    spec = SEGMENTS[segment.lower()]
    facts = []
    for column, (label, number_format, suffix) in PROFILE_FORMATS.items():
        value = row.get(column)
        if pd.notna(value):
            facts.append(f"{label} {value:{number_format}}{suffix}")
    for column in spec.profile_modes:
        value = row.get(f"Top {column}")
        if pd.notna(value):
            facts.append(f"Top {feature_label(column).lower()} {value}")

    selected = str(row.get("Selected Attributes", "")).split(", ")
    evidence = []
    actions = []
    for col in selected:
        avg, top = row.get(f"Avg {col}"), row.get(f"Top {col}")
        if pd.notna(avg):
            evidence.append(f"Average {feature_label(col)}: {avg:.2f}")
        elif pd.notna(top):
            evidence.append(f"{feature_label(col)}: {top} ({row.get(f'Top {col} Share (%)', 0):.1f}%)")
    if "arrival_season" in selected and pd.notna(row.get("Top arrival_season")):
        actions.append(f"Plan offers and staffing for {row['Top arrival_season']} arrivals.")
    if "lead_time" in selected and pd.notna(row.get("Median lead_time")):
        lead = row["Median lead_time"]
        actions.append("Test advance-purchase campaigns." if lead >= 60 else "Test short-lead booking offers." if lead <= 7 else f"Schedule campaigns around the observed {lead:.0f}-day median booking lead time.")
    if "party_composition" in selected and pd.notna(row.get("Top party_composition")):
        party = row["Top party_composition"]
        actions.append({"With Children": "Offer family rooms and child-friendly amenities.", "Solo Adult": "Test single-guest packages.", "Two Adults": "Test two-adult packages.", "Three or More Adults": "Offer group room configurations."}.get(party, "Match room configurations to party composition."))
    if "total_stay_nights" in selected and pd.notna(row.get("Avg total_stay_nights")):
        actions.append("Test weekly rates." if row["Avg total_stay_nights"] >= 7 else "Test packages matched to the observed stay length.")
    if "adr" in selected and pd.notna(row.get("Avg adr")):
        actions.append(f"Test room upgrades or value-added bundles around the observed ADR of {row['Avg adr']:.2f}.")
    if not actions:
        actions.append("Test targeted offers based on the selected attribute patterns above.")
    actions.append("Track conversion, ADR and cancellations to evaluate the proposed actions.")
    opportunity = "; ".join(evidence) or f"Segment represents {row['Share (%)']:.2f}% of records."
    action = "**Opportunity:** " + opportunity + "\\n\\n**Staff Actions:**\\n\\n" + "\\n".join("- " + item for item in actions) + "\\n\\n**Note:** These are descriptive cluster insights and proposed tests, not proven causal effects or guaranteed outcomes."
    return " · ".join(facts), action
