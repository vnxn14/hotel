import pandas as pd

def recommend_booking_segments(profile):
    rows=[]
    for cluster,r in profile.iterrows():
        actions=[]
        if r.get('lead_time',0)>90: actions.append('Run early-bird campaigns and pre-arrival upselling.')
        elif r.get('lead_time',0)<30: actions.append('Use last-minute offers and simplify quick booking.')
        if r.get('total_guests',0)>=3 or r.get('children',0)>0: actions.append('Promote family rooms, child-friendly meals and family packages.')
        if r.get('total_stay_nights',0)>=4: actions.append('Offer long-stay rates and mid-stay services.')
        if r.get('adr',0)>profile['adr'].median(): actions.append('Test premium add-ons and room upgrades.')
        if r.get('total_of_special_requests',0)>=2: actions.append('Prepare personalised pre-arrival service notes.')
        if not actions: actions.append('Test a targeted offer and monitor conversion and booking value.')
        rows.append({'cluster':cluster,'recommendations':actions})
    return rows
