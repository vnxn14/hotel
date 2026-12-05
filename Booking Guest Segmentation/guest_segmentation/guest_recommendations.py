import pandas as pd

def recommend_guest_segments(profile):
    rows=[]
    for cluster,r in profile.iterrows():
        actions=[]
        if r.get('is_repeated_guest',0)>=0.5: actions.append('Create loyalty rewards and returning-guest recognition.')
        else: actions.append('Use welcome offers and post-stay campaigns to encourage a second visit.')
        if r.get('adr',0)>profile['adr'].median(): actions.append('Offer premium services, room upgrades and tailored experiences.')
        if r.get('total_guests',0)>=3 or r.get('children',0)>0: actions.append('Promote family facilities and suitable meal options.')
        if r.get('previous_cancellations',0)>0: actions.append('Review cancellation communication and flexible policy options.')
        if not actions: actions.append("Personalise offers using the segment most common room and meal preferences.")
        rows.append({'cluster':cluster,'recommendations':actions})
    return rows
