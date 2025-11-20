import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
import plotly.graph_objects as go 
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import plotly.express as px


st.markdown("<h1 style='text-align: center; font-size: 60px;'> REAL ESTATE DATA ANALYSIS </h1>", unsafe_allow_html=True)
st.write("")
df=pd.read_csv("DATA.csv")

df=df.drop_duplicates().reset_index(drop=True)

st.subheader("OVERVIWE OF THE PROJECT")
st.write(df.head())
st.write(df.describe())
st.write("Missing Values",df.isnull().sum())
st.write("Duplicates",df.duplicated().sum())

# remove duplicate
df=df.drop_duplicates()

# count unique categories
# ----------------------
unique_categories={
    "property_type": df["property_type"].nunique(),
    "neighborhood_types": df["neighborhood"].nunique(),
    "garage_spaces": df["garage_spaces"].nunique(),
    "views_types": df["view"].nunique(),
    "heating_type": df["heating_type"].nunique(),
    "cooling_type": df["cooling_type"].nunique(),
    "foundation_type": df["foundation_type"].nunique(),
    "roof_material": df["roof_material"].nunique()
}
fig=go.Figure(go.Bar(
    x=list(unique_categories.keys()),
    y=list(unique_categories.values()),
    marker_color="blue"
))
fig.update_layout(
    title="Number of Unique Categories in Property Dataset",
    xaxis_title="Category",yaxis_title="Unique Values Count",
    template="plotly_white"
)

st.plotly_chart(fig,use_container_width=True)

# total renovation_cost
total_renovation_cost=df["renovation_cost"].sum(axis=0)
total_selling_price=df["selling_price"].sum(axis=0)
overall_profit=total_selling_price-total_renovation_cost

chart=["Total Renovation Cost","Total Selling Price","Overall Profit"]
values=[total_renovation_cost,total_selling_price,overall_profit]

fig2=go.Figure(go.Pie(labels=chart,values=values,textinfo="percent+label")
)
fig2.update_layout(title="COST")
st.plotly_chart(fig2,use_container_width=True)

# renovation_year which is held before the 2000
renovation_y=df[df["renovation_year"]<2000].shape[0]
renovation_ye=df[df["renovation_year"]>2000].shape[0]

chart=["Renovation Before 2000","Renovation After 2000"]
values=[renovation_y,renovation_ye]

fig3=go.Figure(go.Pie(
    values=values,labels=chart,textinfo="percent+label"
))
fig3.update_layout(title="CHART SHOWS RENOVATION YEARS")
st.plotly_chart(fig3,use_container_width=True)

# Property Type vs Price
# Which types of properties (house, townhouse, condo, apartment) sell at higher prices?
property_type1=df.groupby("property_type")["selling_price"].sum()
highest_property_type1_name=property_type1.idxmax()
lowest_property_type1_name=property_type1.idxmin()
highest_property=property_type1.max()
lowest_property=property_type1.min()
# print(f"highest propert which is {highest_property_type1_name} with the price of {highest_property}")
# print(f"lowest propert which is {lowest_property_type1_name} with the price of {lowest_property}")

# Assign colors
colors = []
for category in property_type1.index:
    if category == highest_property_type1_name:
        colors.append("green")     # Highlight highest
    elif category == lowest_property_type1_name:
        colors.append("red")       # Highlight lowest
    else:
        colors.append("blue")      # Normal bars
fig4=go.Figure()
fig4.add_trace(go.Bar(
    x=property_type1.index,y=property_type1.values,marker_color=colors,
     text=[
        "Highest" if cat == highest_property_type1_name else
        "Lowest" if cat == lowest_property_type1_name else ""
        for cat in property_type1.index
    ],
    textposition="outside"
))
fig4.update_layout(
    title="Chart show the each category total selling price ",xaxis_title="category",
    yaxis_title="Price",template="plotly_white"
)
st.plotly_chart(fig4,use_container_width=True)


# Encode categorical columns
df_encoded = pd.get_dummies(df, drop_first=True)

# Features and target
X = df_encoded.drop('selling_price', axis=1)
y = df_encoded['selling_price']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestRegressor()
model.fit(X_train, y_train)

# Get importance
importances = pd.Series(model.feature_importances_, index=X.columns)
importances = importances.sort_values(ascending=False)
importances_percent = (importances * 100).round(2)  # Convert to percentage and round
# importances_percent = importances_percent.round(2)  # Then round


st.subheader("Feature Importance (Random Forest)")
st.write(importances.head(10))

# Plot
top_features = importances.head(10).reset_index()
top_features.columns = ['Feature', 'Importance (%)']

fig = px.bar(top_features, 
             x='Feature', 
             y='Importance (%)', 
             title="Top 10 Features Influencing Property Price")

# Add a unique key to avoid duplicate ID error
st.plotly_chart(fig, use_container_width=True, key="feature_importance_chart")

# bedrooms wise total price 
bedrooms=df.groupby("bedrooms")["selling_price"].sum()
unique_bedroom=df["bedrooms"].unique()
palette=sns.color_palette("husl",len(unique_bedroom))
palette_hex=["rgb({},{},{})".format(int(r*255),int(g*255),int(b*255))for r,g,b in palette]
brand_color={brand: palette_hex[i %len(palette_hex)]for i,brand in enumerate(unique_bedroom)}
fig5=go.Figure()
fig5.add_trace(go.Bar(x=bedrooms.index,y=bedrooms.values,
                      marker_color=[brand_color[b]for b in bedrooms.index]
))
fig5.add_hline(
    y=bedrooms.mean(),line_dash="dash",line_color="Black",
    annotation_text="Average",annotation_position="top left"
)
fig5.update_layout(
    title="PER BEDROOM TOTAL PRICE",xaxis_title="BEDROOM",
    yaxis_title="PRICE",template="plotly_white"
)
st.plotly_chart(fig5,use_container_width=True)

# pool wise price
pool=df.groupby("pool")["selling_price"].sum()
# bar chart show the pool wise price 

fig6=go.Figure()
fig6.add_trace(go.Bar(
    x=pool.index,
    y=pool.values,
    marker_color=[brand_color.get(b, "gray") for b in pool.index]
))
fig6.update_layout(
    title="CHART SHOW THE PRICE OF POOL WITH OR WITHOUT",
    xaxis_title="POOL",yaxis_title="Price",template="plotly_white"
)
st.plotly_chart(fig6,use_container_width=True)

# fireplace wise price
fireplace=df.groupby("fireplace")["selling_price"].sum()

# chart show the price of fireplace with or without 
fig7=go.Figure()
fig7.add_trace(go.Bar(x=fireplace.index,y=fireplace.values,
                      marker_color=[brand_color.get(b,"yellow")for b in fireplace.index]
))
fig7.update_layout(
    title="CHART SHOW THE PRICE OF fireplace WITH OR WITHOUT ",
    xaxis_title="Fireplace",yaxis_title="Price",template="plotly_white"
)
st.plotly_chart(fig7,use_container_width=True)

# view wise price
view=df.groupby("view")["selling_price"].sum()
fig8=go.Figure()
fig8.add_trace(go.Bar(
    x=view.index,y=view.values,marker_color=[brand_color.get(b,"white")for b in view.index]
))
fig8.update_layout(
    title="CHART SHOW THE PRICE OF view wise price",
    xaxis_title="view Type",yaxis_title="Price",template="plotly_white"
)
st.plotly_chart(fig8,use_container_width=True)

# heating_type wise price 
heating_type=df.groupby("heating_type")["selling_price"].sum()
fig28=go.Figure()
fig28.add_trace(go.Bar(
    x=heating_type.index,y=heating_type.values,marker_color=["skyblue","green","yellow"]
))
fig28.update_layout(
    title="Heating type wise price ",xaxis_title="types",yaxis_title="price",
    template="plotly_white"
)
st.plotly_chart(fig28,use_container_width=True)

# cooling_type wise group 
cooling_type=df.groupby("cooling_type")["selling_price"].sum()
fig9=go.Figure()
fig9.add_trace(go.Bar(
    x=cooling_type.index,y=cooling_type.values,
    marker_color=[brand_color.get(b,"green")for b in cooling_type.index]
))
fig9.update_layout(
    title="CHART SHOW THE PRICE OF ON THE BASES cooling type",xaxis_title="COOLING TYPE",
    yaxis_title="Price",template="plotly_white"

)
st.plotly_chart(fig9,use_container_width=True)

# roof_material wise price 
roof_material=df.groupby("roof_material")["selling_price"].sum()
fig10=go.Figure()
fig10.add_trace(go.Bar(
    x=roof_material.index,y=roof_material.values,marker_color="red"
))
fig10.update_layout(
    title="CHART SHOW THE PRICE OF ON THE BASES ROOF type",xaxis_title="ROOF TYPE",
    yaxis_title="Price",
    template="plotly_white"
)
st.plotly_chart(fig10,use_container_width=True)

# garage_spaces wise price 
garage_spaces1=df.groupby("garage_spaces")["selling_price"].sum()
fig11=go.Figure()
fig11.add_trace(go.Bar(
    x=garage_spaces1.index,y=garage_spaces1.values,marker_color="white"
))
fig11.update_layout(
    title="group by chart show the garage_spaces",xaxis_title="Garage Spaces",yaxis_title="price",template="plotly_white"
)
st.plotly_chart(fig11,use_container_width=True)
# =============================
# Yearly Listing Trend
# =============================

# Convert listing_date to datetime
df["listing_date"] = pd.to_datetime(df["listing_date"])

# Extract year
df["listing_year"] = df["listing_date"].dt.year
yearly_listing = df.groupby("listing_year")["selling_price"].sum().sort_index()

# Plot
fig = go.Figure()
fig.add_trace(go.Scatter(
    x=yearly_listing.index,
    y=yearly_listing.values,
    mode="lines+markers",
    line=dict(width=3),
    marker=dict(size=8),
    name="Yearly Listing Trend"
))

fig.update_layout(
    title="Yearly Property Listing Trend",
    xaxis_title="Year",
    yaxis_title="Total Sales Price",
    template="plotly_white",
    hovermode="x unified",
    xaxis=dict(showgrid=True, gridwidth=1, gridcolor="lightgray"),
    yaxis=dict(showgrid=True, gridwidth=1, gridcolor="lightgray")
)

st.plotly_chart(fig, use_container_width=True)

# heatmap
correlation = df.corr(numeric_only=True).round(2)
fig_corr = go.Figure(data=go.Heatmap(
    z=correlation.values,
    x=correlation.columns,
    y=correlation.index,
    colorscale="RdBu",          
    reversescale=True,
    zmin=-1,
    zmax=1,
    colorbar=dict(title="Correlation")
))

fig_corr.update_layout(
    title="Correlation Between Numerical Features",
    xaxis_title="Features",
    yaxis_title="Features",
    template="plotly_white",
    xaxis=dict(tickangle=45)
)

st.plotly_chart(fig_corr, use_container_width=True)
# distance_to_school
df["school_distance_category"] = df["distance_to_school"].apply(
    lambda x: "Near" if x <= 5 else "Far")
print(df[["distance_to_school", "school_distance_category"]])

#Average price for “Near” and “Far” categories
avg_price_near_far=df.groupby('school_distance_category')["selling_price"].mean().round(2)

# year_built
df["year_built_category"]=df["year_built"].apply(lambda x: "Before 2000" if x<2000 else "After 2000")
avg_year=df.groupby("year_built_category")["selling_price"].mean().round(2)

fig14=go.Figure()
fig14.add_trace(go.Bar(
    x=avg_year.index,y=avg_year.values,marker_color=['#ff0000', '#00ff00'],marker_line_color="black",marker_line_width=1.5,text=avg_year.values,textposition="outside"
))
fig14.update_layout(
    title="Average Selling Price: before vs after 2000",xaxis_title="Before After 2000 Category",yaxis_title="Average Selling Price",template="plotly_white"
)
st.plotly_chart(fig14,use_container_width=True)

# lot_size 
df['lot_size_category']=df["lot_size"].apply(lambda x: "small" if x<=3 else "medium" if x<=6 else "big")

# average price for lot size
avg_lot_size=df.groupby("lot_size_category")["selling_price"].mean().round(2)

fig15=go.Figure()
fig15.add_trace(go.Bar(
    x=avg_lot_size.index,y=avg_lot_size.values,marker_color=['#ff0000', '#00ff00',"#00f7ff"],marker_line_color="black",marker_line_width=1.5,text=avg_lot_size.values,textposition="outside"
))
fig15.update_layout(
    title="Average Selling Price: By lot size",xaxis_title="lot size Category",yaxis_title="Average Selling Pric",template="plotly_white"
)
st.plotly_chart(fig15,use_container_width=True)

# garage_spaces
df['garage_spaces_category']=df["garage_spaces"].apply(lambda x:"Small House" if x==0 else "Medium House" if x==1 else "Big House" if x>=3 else "Outclass")
print(df[["garage_spaces","garage_spaces_category"]])

# average price for lot size
avg_garage_spaces=df.groupby("garage_spaces_category")["selling_price"].mean().round(2)
print(f"\nThe average price of the propert By the LOT size \n{avg_garage_spaces}")

# Calculate average selling price for properties with pool and without pool
small_avg = df[df["garage_spaces"] == 0]["selling_price"].mean()
medium_avg = df[df["garage_spaces"] == 1]["selling_price"].mean()
big_avg = df[df["garage_spaces"] >= 3]["selling_price"].mean()

print(f"Average price for Small House: {small_avg:.2f}")
print(f"Average price for Medium House: {medium_avg:.2f}")
print(f"Average price for Big House: {big_avg:.2f}")

# Percentage difference compared to Small House
medium_diff = ((medium_avg - small_avg) / small_avg) * 100
big_diff = ((big_avg - small_avg) / small_avg) * 100

# pool
df["pool_category"]=df["pool"].apply(lambda x:"HAS POOL"if x=="TRUE" else "NO POOL")
avg_pool=df.groupby("pool_category")["selling_price"].mean().round(2)

# Calculate average selling price for properties with pool and without pool
pool_avg = df[df["pool"] == True]["selling_price"].mean()
no_pool_avg = df[df["pool"] == False]["selling_price"].mean()
difference = ((pool_avg - no_pool_avg) / no_pool_avg) * 100
# bar chart 
fig17=go.Figure()
fig17.add_trace(go.Bar(
    x=avg_pool.index,y=avg_pool.values,marker_color=["#2cd4c6", "#0e37ed"],
    marker_line_color="black",marker_line_width=1.5,
    text=avg_pool.values,textposition="outside"
))
fig17.update_layout(
    title="Average Selling Price by Pool",
    xaxis_title="Pool Category",yaxis_title="Average Selling Pric",
    template="plotly_white"
)
st.plotly_chart(fig17,use_container_width=True)

# fireplace 
df["fireplace_category"]=df["fireplace"].apply(lambda x:"Has fireplace"if x else "No fireplace")
avg_fireplace=df.groupby("fireplace_category")["selling_price"].mean().round(2)

fig18=go.Figure()
fig18.add_trace(go.Bar(
    x=avg_fireplace.index,y=avg_fireplace.values,marker_color=["#2cd4c6", "#0e37ed"],
    marker_line_color="black",marker_line_width=1.5,
    text=avg_fireplace.index,textposition="outside"
))
fig18.update_layout(
    title="Average Selling Price:  By fireplace",
    xaxis_title="fireplace Category",
    yaxis_title="Average Selling Price",template="plotly_white"
)
st.plotly_chart(fig18,use_container_width=True)

# view
df["view_category"]=df["view"].apply(lambda x:"Ocean" if x=="ocean" else "City" if x=="city" else "Mountain" if x== "mountain" else "other")
avg_view=df.groupby("view_category")["selling_price"].mean().round(2)

fig19=go.Figure()
fig19.add_trace(go.Bar(
    x=avg_view.index,y=avg_view.values,marker_color=["#2cd4c6", "#0e37ed","#10ebd8"],
    marker_line_color="black",marker_line_width=1.5,
    text=avg_view.index,textposition="outside"
))
fig19.update_layout(
    title="Average Selling Price:  By VIEW",xaxis_title="VIEW Category",
    yaxis_title="Average Selling Price",template="plotly_white"
)
st.plotly_chart(fig19,use_container_width=True)

# distance_to_hospital
df["distance_to_hospital_category"]=df["distance_to_hospital"].apply(lambda x: "Near" if x<=6 else "Far")
avg_distance_to_hospital=df.groupby("distance_to_hospital_category")["selling_price"].mean().round(2)

fig20=go.Figure()
fig20.add_trace(go.Bar(
    x=avg_distance_to_hospital.index,y=avg_distance_to_hospital.values,
    marker_color=["#2cd4c6", "#0e37ed"],marker_line_color="black",
    marker_line_width=1.5,text=avg_distance_to_hospital.index,textposition="outside"
))
fig20.update_layout(
    title="Average Selling Price:  By Hospital distance Near or Far",
    xaxis_title="Hospital Category",yaxis_title="Average Selling Price"
)
st.plotly_chart(fig20,use_container_width=True)

# distance_to_grocery_store
df["distance_to_grocery_store_category"]=df["distance_to_grocery_store"].apply(lambda x: "Near" if x<=3.5 else "Far")
avg_distance_to_grocery_store=df.groupby("distance_to_grocery_store_category")["selling_price"].mean().round(2)

fig21=go.Figure()
fig21.add_trace(go.Bar(
    x=avg_distance_to_grocery_store.index,y=avg_distance_to_grocery_store.values,
    marker_color=["#2cd4c6", "#0e37ed"],marker_line_color="black",marker_line_width=1.5
    ,text=avg_distance_to_grocery_store.index,textposition="outside"
))
fig21.update_layout(
    title="Average Selling Price:  By Grocery Store Near or Far",xaxis_title="Grocery Store Category"
    ,yaxis_title="Average Selling Price",
    template="plotly_white"
)
st.plotly_chart(fig21,use_container_width=True)

# crime_rate
df["crime_rate_category"]=df["crime_rate"].apply(lambda x: "good" if x <= 1.5 else "fair" if x<=5 else "very poor" if x>10 else "poor")
avg_crime_rate=df.groupby("crime_rate_category")["selling_price"].mean().round(2)

fig22=go.Figure()
fig22.add_trace(go.Bar(
    x=avg_crime_rate.index,y=avg_crime_rate.values,marker_color=["#2cd4c6", "#0e37ed","#10ebd8"],
    marker_line_color="black",marker_line_width=1.5,text=avg_crime_rate.index,
    textposition="outside"
))
fig22.update_layout(title="Average Selling Price:  By CRIME RATE",
                    xaxis_title="CRIME RATE Category",yaxis_title="Average Selling Price"
                    )

st.plotly_chart(fig22,use_container_width=True)

# heating_type
df["heating_type_category"]=df["heating_type"].apply(lambda x: "Gas" if x== "gas" else "Oil" if x== "oil" else "Electric" if x=="electric" else "other")
avg_heating_type=df.groupby("heating_type_category")["selling_price"].mean().round(2)

fig23=go.Figure()
fig23.add_trace(go.Bar(
    x=avg_heating_type.index,y=avg_heating_type.values,marker_color=["#2cd4c6", "#0e37ed","#1d2f83"],
    marker_line_color="black",
    marker_line_width=1.5,text=avg_heating_type.index,textposition="outside"
))
fig23.update_layout(
    title="Average Selling Price:  By Heating Type",
    yaxis_title="Average Selling Price",
    xaxis_title="Heating Type Categor",template="plotly_white"
)
st.plotly_chart(fig23,use_container_width=True)

# cooling_type
df["cooling_type_category"]=df["cooling_type"].apply(lambda x: "None" if x=="none" else "Central" if x=="central" else "Window" if x=="window" else "other")
avg_cooling_type=df.groupby("cooling_type_category")["selling_price"].mean().round(2)
fig24=go.Figure()
fig24.add_trace(go.Bar(
    x=avg_cooling_type.index,y=avg_cooling_type.values,marker_color=["#2cd4c6", "#0e37ed","#10ebd8"],
    marker_line_color="black",
    marker_line_width=1.5,text=avg_cooling_type.index,textposition="outside"
))
fig24.update_layout(
    title="Average Selling Price:  By Cooling Type",
    xaxis_title="Cooling Type Category",
    yaxis_title="Average Selling Price",
    template="plotly_white"
)
st.plotly_chart(fig24,use_container_width=True)

# foundation_type
df["foundation_type_category"]=df["foundation_type"].apply(lambda x: "Slab" if x=="slab" else "Basement" if x=="basement" else "Crawl space" if x=="crawl space" else "other")
avg_foundation_type=df.groupby("foundation_type_category")["selling_price"].mean().round(2)

fig25=go.Figure()
fig25.add_trace(go.Bar(
    x=avg_foundation_type.index,y=avg_foundation_type.values,marker_color=["#2cd4c6", "#0e37ed","#10ebd8"],
    marker_line_color="black",marker_line_width=1.5,text=avg_foundation_type.index,textposition="outside"
))
fig25.update_layout(
    title="Average Selling Price:  By Foundation Type",xaxis_title="Foundation Type Categor",
    yaxis_title="Average Selling Price",template="plotly_white"
)

st.plotly_chart(fig25,use_container_width=True)


# roof_material
df["roof_material_category"]=df["roof_material"].apply(lambda x: "Metal" if x=="metal" else "Tile" if x=="tile" else "Asphalt" if x=="asphalt" else "other")
avg_roof_material=df.groupby("roof_material")["selling_price"].mean().round(2)
fig26=go.Figure()
fig26.add_trace(go.Bar(
    x=avg_roof_material.index,y=avg_roof_material.values,
    marker_color=["#2cd4c6", "#0e37ed"],marker_line_color="black",marker_line_width=1.5,
    text=avg_roof_material.index,textposition="outside"
))
fig26.update_layout(
    title="Average Selling Price:  By Roof material",xaxis_title="Roof Material Category",
    yaxis_title="Average Selling Price",template="plotly_white"
)
st.plotly_chart(fig26,use_container_width=True)

# energy_efficiency_rating
df["energy_efficiency_rating_category"]=df["energy_efficiency_rating"].apply(lambda x: "Good" if x<=3 else "Fair" if x<=6 else "Poor" if x>=7 else "very poor")
avg_energy_efficiency_rating=df.groupby("energy_efficiency_rating_category")["selling_price"].mean().round(2)
fig27=go.Figure()
fig27.add_trace(go.Bar(
    x=avg_energy_efficiency_rating.index,y=avg_energy_efficiency_rating.values,marker_color=["#2cd4c6", "#0e37ed","#0d2385"],
    marker_line_color="black",marker_line_width=1.5,text=avg_energy_efficiency_rating.index,textposition="outside"

))
fig27.update_layout(
    title="Average Selling Price:  By Energy Efficiency Rating",xaxis_title="",yaxis_title="",template="plotly_white"
)
st.plotly_chart(fig27,use_container_width=True)

# property_tax
df["property_tax_category"]=df["property_tax"].apply(lambda x: "Low" if x<=1800 else "Medium" if x<=2700 else "High" if x<=3500 else "Very High")
avg_property_tax=df.groupby("property_tax_category")["selling_price"].mean().round(2)
fig28=go.Figure()
fig28.add_trace(go.Bar(
    x=avg_property_tax.index,y=avg_property_tax.values,marker_color=["#2cd4c6", "#0e37ed","#0ecbed"],marker_line_color="black",
    marker_line_width=1.5,text=avg_property_tax.index,textposition="outside"
))
fig28.update_layout(
    title="Average Selling Price:  By Property Tax",xaxis_title="Property Tax Category",
    yaxis_title="Average Selling Price",template="plotly_white"
)
# hoa_fee
df["hoa_fee_category"]=df["hoa_fee"].apply(lambda x: "Low" if x<=150 else "Medium" if x<=210 else "High" if x<=380 else "Very High")
avg_hoa_fee=df.groupby("hoa_fee_category")["selling_price"].mean().round(2)

fig29=go.Figure()
fig29.add_trace(go.Bar(
    x=avg_hoa_fee.index,y=avg_hoa_fee.values,marker_color=["#2cd4c6", "#0e37ed","#0eed63","#199715"],marker_line_color="black",marker_line_width=1.5,
    text=avg_hoa_fee.index,textposition="outside"
))
st.plotly_chart(fig29,use_container_width=True)

# median_income
df["median_income_category"]=df["median_income"].apply(lambda x: "Low" if x<=50000 else "Medium" if x<=95000 else "High" if x<=120000 else "Very High")
avg_median_income=df.groupby("median_income_category")["selling_price"].mean().round(2)

fig16=go.Figure()
fig16.add_trace(go.Bar(
    x=avg_median_income.index,y=avg_median_income.values,marker_color=["#00ffea", "#002fff","#3eff18", "#b9c420"],
    marker_line_color="black",marker_line_width=1.5,text=avg_median_income.values,textposition="outside"
))
fig16.update_layout(
    title="Average Selling Price:  By Median Income",xaxis_title="Median Income Category",yaxis_title="Average Selling Price",template="plotly_white"
)
st.plotly_chart(fig16,use_container_width=True)



