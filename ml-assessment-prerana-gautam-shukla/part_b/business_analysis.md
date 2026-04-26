#                                                               Part B: Business Case Analysis

---------------------------------------------------------------------------------------------------------------------------------------------------

## B1. Problem Formulation

### B1(a) - Machine Learning Problem

Problem -   Train a regression model to estimate units sold for each promotion type given a store’s specific environmental features. 
            Goal is to systematically select the promotion that maximizes the predicted sales outcome for each location.

Input (Context): Store and market environmental features
Action:          Select one of five promotion strategies
Target Variable: Items sold
Objective:       Predict which promotion policy maximizes expected sales.

The input features I would use would be store characteristics like location type (urban, semi-urban, rural), store size, and local competition density describe the environment a store operates in. Also which of the five promotion types is active that month. Also features like the time of the year, season, occassion driven, pay-day driven etc to help the model pick up on seasonal and calendar-driven patterns.

This seems to be a "supervised regression" problem. It is supervised because we have historical data where we already know the outcome — past months where we know which promotion ran and how many items were sold. It is regression rather than classification because the target variable is a continuous number, not a category.

---------------------------------------------------------------------------------------------------------------------------------------------------

### B1(b) - Target Variable Selection

Items sold is a more relaible target variable for this problem because revenue can prove to be misleading. The reasons are as follows - 

1.  Different promotions affect the price of items, hence revenue, differently. So it will be difficult to ascertain the effectiveness of a promotion as the   revenue will be driven both by volume and promotion-price of an item. How will you find out whether the revenue is more because the volume sold was more or because price discount was less?

2. Higher sale of Expensive items can mislead us into thinking a promotion strategy is effective. Knowing the items sold removes any such ambiguity.

The broader principle it illustrates is this - 
We should choose a target variable that reflects the true objective, not just an available metric.
For a retailer trying to understand which promotions actually move product, sales volume is a much cleaner and more honest measure of that.

---------------------------------------------------------------------------------------------------------------------------------------------------

### B1(c) - Modeling Strategy

A single model trained across all 50 stores would be clubbing together stores that behave very differently, not just in terms of regular sales, but also in terms of effectiveness of various promotion strategies. A small rural store and a large urban store may respond to a BOGO promotion in completely opposite ways. A global model would struggle to capture both patterns well simultaneously.

A more sensible approach would be to segment stores into groups based on shared characteristics such as location type, store size etc, and train a separate model for each segment. 
This handles heterogeneity much better than one global model. We can capture the unique interactions between location and promotional effectiveness using this model.

---------------------------------------------------------------------------------------------------------------------------------------------------

## B2. Data and EDA Strategy

### B2(a) — Data Integration

Each of the four tables capture a different dimension of data in a given store in a given month, so the join strategy needs to bring all of these together at a common level of detail.

We can perform a left join from the transactions table to promotion_details (on promotion ID), then to store_attributes (on store ID), and finally to the calendar (on date).

Final Grain - The final grain should be one row = one store, per month. 

Aggregations: I will aggregate transaction-level data to the monthly store level by summing items_sold and revenue, and calculating the average_basket_size, while ensuring the promotion ID is carried over as the active promo for that month.

---------------------------------------------------------------------------------------------------------------------------------------------------

### B2(b) — EDA Strategy

1. The first thing I would look at is the distribution of the target variable — a histogram of monthly items_sold across all store-months. It will help me check whether the distribution is symmetric or skewed, and whether there are obvious outliers (a store reporting ten times the normal volume in one month, for instance). A heavily skewed target can cause models to chase outliers, so this would influence whether any transformation is needed before training.

2. I would plot average items sold by promotion type, as a box plot, to get a sense of which promotions tend to perform best across the board. If one promotion type dominates almost every store and month, that is useful context. If the distributions heavily overlap, it tells me the promotion effect is highly conditional on other factors — which would push me toward more complex interaction features.

3. I would also look at promotion performance broken down by location type and store size using a heatmap or grouped bar chart. If BOGO consistently outperforms in urban stores but underperforms in rural ones, that interaction needs to be captured in the model.

4. I would examine seasonality — plotting average items_sold by month across the full three-year dataset. Fashion retail is inherently seasonal, and if December and the festival months show consistently higher volumes, I want the model to capture that.

---------------------------------------------------------------------------------------------------------------------------------------------------

### B2(c) — Handling the Promotion Imbalance

If 80% of historical transactions occurred without any active promotion, the model has seen far more examples of the "no promotion" baseline than any individual promotion type. The risk is that it learns to predict items_sold reasonably well in the average, promotion-free case while being relatively poor at distinguishing between, say, BOGO and Loyalty Points — because it has seen far fewer examples of each.

The most straightforward approach is to apply sample weights during training, giving promotion-period observations higher weight so the model pays more attention to those cases when updating its parameters. We can train the model to predict the difference between items_sold in a promotion month and that store's baseline. This captures what we actually care about (the incremental effect of each promotion) and removes the imbalance issue entirely, since every row in that dataset would be a promotion observation.

---------------------------------------------------------------------------------------------------------------------------------------------------

## B3. Model Evaluation and Deployment

### B3(a) — Setting Up the Train-Test Split

A random train-test split would be inappropriate because the data spans three years of monthly store-level observations. The reason is temporal leakage. The model would effectively be trained on future information and then tested on the past, which produces evaluation scores that look strong but have no relationship to how the model will perform when deployed on future months.

The correct approach is a temporal split: train on the first two and a half years of data (roughly months 1–30) and test on the most recent six months (months 31–36). This simulates the situation the deployed model will face — learning from the past to make predictions about the future.

For evaluation metrics, I would use RMSE (Root Mean Squared Error) and MAE (Mean Absolute Error). RMSE is useful because it penalises large errors more heavily — a recommendation that is off by 100 items in one store matters more than being off by 10 items in ten stores, and RMSE reflects that. MAE is easier to communicate to a business audience because it answers a simple question: on average, how many items is the model's prediction off by? If MAE is 20 items and stores typically sell 250–300 items per month, that is about 7–8% average error.

---------------------------------------------------------------------------------------------------------------------------------------------------

### B3(b) — Explaining Different Recommendations for the Same Store

In order to explain why December and March produce different winners for Store 12, I would start by pulling the feature importance scores from the trained model and then looking specifically at which features carry the most weight in the predictions for each scenario. 
In December, it is very likely that festival flags and month-end indicators are driving the output significantly as these are periods when customers are already motivated to buy, and a Loyalty Points Bonus rewards repeat purchases during a naturally high-engagement window. In March, with no festivals and possibly lower competition density, the model may be weighting location type and baseline footfall more heavily, where a Flat Discount is more effective at drawing in price-sensitive customers who need an external reason to visit.

This is the narrative I'd use to communicate this observation to the marketing team: "In December, the model sees that your customers are already in a buying mood because of the festival season, so it recommends a reward for loyalty. In March, the same customers need more of an incentive to come in, so a straightforward discount is the stronger signal."

---------------------------------------------------------------------------------------------------------------------------------------------------

### B3(c) — Deployment and Monitoring

Once the model is trained and evaluated, the first step is saving it in a way that preserves the entire preprocessing pipeline alongside the model itself — not just the model weights. Using a tool like joblib, the full pipeline object (encoding, scaling, and model) can be saved as a single file. This matters because when new data arrives next month, it needs to go through exactly the same transformations the training data did, without any manual steps that could introduce inconsistency.

At the start of each month, the operations team would prepare a fresh input table ,with one row per store, containing that month's promotion assignment (all five options, to score each one), the current store attributes, and the calendar flags for the upcoming month. This table is fed into pipeline.predict(), which handles all the preprocessing automatically and returns a predicted items_sold value for every store-promotion combination. The marketing team then sees a ranked recommendation for each store based on which promotion type scored highest.

For monitoring, the most important signal is prediction error drift which means comparing the model's predictions from the previous month against what actually happened. If RMSE starts climbing consistently above its training-era baseline, that is a sign the world has changed in a way the model has not seen. I would set a threshold — perhaps a 15–20% sustained increase in MAE over three consecutive months — as the trigger for scheduling a retrain. Beyond accuracy, it is also worth monitoring data drift: if the distribution of input features starts shifting (a new competitor opening near several stores, for example, which changes competition_density significantly), the model may still appear accurate for a while before the performance drop becomes visible, so catching distributional changes early gives the team time to act before it affects recommendations.

---------------------------------------------------------------------------------------------------------------------------------------------------
