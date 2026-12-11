import pandas as pd

balls = pd.read_csv("DATA/ball_by_ball.csv", low_memory=False)

print("Total delivery records:", len(balls))
print("Total matches:", balls["match_id"].nunique())

first_match_id = balls["match_id"].iloc[0]

first_innings = balls[
    (balls["match_id"] == first_match_id) & (balls["innings"] == 1)
]

columns = ["overid", "over_ball_num", "striker_name", "bowler_name", "runs"]

print("\nMatch ID:", first_match_id)
print(first_innings[columns].head(10).to_string(index=False))

scoreboard = first_innings.copy()

scoreboard["delivery_runs"] = (
    scoreboard["runs"]
    + scoreboard["extras1_runs"].fillna(0)
    + scoreboard["extras_2_runs"].fillna(0)
)

scoreboard["team_score"] = scoreboard["delivery_runs"].cumsum()

print("\nPehli 10 deliveries ka scoreboard:")
print(
    scoreboard[["overid", "over_ball_num", "delivery_runs", "team_score"]]
    .head(10)
    .to_string(index=False)
)

# Dataset mein no-ball ka label "Overstep" hai.
scoreboard["legal_ball"] = ~scoreboard["extras_type"].isin(["wide", "Overstep"])

# True ko 1 aur False ko 0 bana kar legal balls gino.
legal_balls = scoreboard["legal_ball"].astype(int)
legal_balls_before = legal_balls.cumsum() - legal_balls

# Abhi 20-over innings ka example le rahe hain: 20 * 6 = 120 balls.
scoreboard["balls_left_before"] = 120 - legal_balls_before

print("\nHar delivery se pehle kitni balls bachi thi:")
columns = ["overid", "over_ball_num", "legal_ball", "balls_left_before"]
print(scoreboard[columns].head(10).to_string(index=False))

first_innings_total = scoreboard["team_score"].iloc[-1]
chase_target = first_innings_total + 1

print("\nFirst innings total:", first_innings_total)
print("Chase target:", chase_target)

chase = balls[
    (balls["match_id"] == first_match_id) & (balls["innings"] == 2)
].copy()

chase["delivery_runs"] = (
    chase["runs"]
    + chase["extras1_runs"].fillna(0)
    + chase["extras_2_runs"].fillna(0)
)

chase["score_before"] = chase["delivery_runs"].cumsum() - chase["delivery_runs"]
chase["runs_needed_before"] = chase_target - chase["score_before"]

print("\nChase ki pehli 10 deliveries:")
columns = ["overid", "over_ball_num", "score_before", "runs_needed_before"]
print(chase[columns].head(10).to_string(index=False))

# Wide aur no-ball legal balls mein count nahi hoti.
chase["legal_ball"] = ~chase["extras_type"].isin(["wide", "Overstep"])
legal_balls = chase["legal_ball"].astype(int)
legal_balls_before = legal_balls.cumsum() - legal_balls

# Is 20-over example mein chase 120 balls se shuru hoti hai.
chase["balls_left_before"] = 120 - legal_balls_before
overs_left = chase["balls_left_before"] / 6

# RRR tabhi calculate karo jab balls baaki hon.
chase["required_run_rate"] = (
    chase["runs_needed_before"] / overs_left.where(overs_left > 0)
).round(2)

print("\nChase ki pehli 10 deliveries ka required run rate:")
columns = [
    "overid",
    "over_ball_num",
    "runs_needed_before",
    "balls_left_before",
    "required_run_rate",
]

print(chase[columns].head(10).to_string(index=False))

wicket_on_delivery = (
    chase["is_wicket"].astype(str).str.lower().eq("true").astype(int)
)

chase["wickets_lost_before"] = (
    wicket_on_delivery.cumsum() - wicket_on_delivery
)
chase["wickets_in_hand"] = 10 - chase["wickets_lost_before"]

# Sirf pehli aur doosri innings ki rows lo.
main_innings = balls[balls["innings"].isin([1, 2])]

# Har match mein kitni alag innings hain, woh gino.
innings_per_match = main_innings.groupby("match_id")["innings"].nunique()

# Jin matches mein innings 1 aur innings 2 dono hain, unki IDs lo.
matches_with_both = innings_per_match[innings_per_match == 2].index

print("\nMatches with both innings:", len(matches_with_both))
print("First 5 match IDs:", matches_with_both[:5].tolist())

match_details = pd.read_csv("DATA/matches.csv")

# Sirf un matches ki pehli innings lo jinki dono innings available hain.
first_innings_all = main_innings[
    (main_innings["innings"] == 1)
    & (main_innings["match_id"].isin(matches_with_both))
].copy()

first_innings_all["delivery_runs"] = (
    first_innings_all["runs"]
    + first_innings_all["extras1_runs"].fillna(0)
    + first_innings_all["extras_2_runs"].fillna(0)
)

# Har match ki pehli innings ke saare runs jodo.
targets = (
    first_innings_all.groupby("match_id", as_index=False)["delivery_runs"]
    .sum()
    .rename(columns={"delivery_runs": "first_innings_total"})
)

# match_id se har match ka revised target jodo.
targets = targets.merge(
    match_details[["match_id", "revised_target"]],
    on="match_id",
    how="left",
    validate="one_to_one",
)

revised = pd.to_numeric(targets["revised_target"], errors="coerce")
targets["chase_target"] = revised.where(
    revised > 0, targets["first_innings_total"] + 1
)

print("\nPehle 5 matches ke chase targets:")
print(targets.head(5).to_string(index=False))
print("Matches with revised target:", (revised > 0).sum())

# Dono innings wale matches ki sirf doosri innings lo.
chase_all = main_innings[
    (main_innings["innings"] == 2)
    & (main_innings["match_id"].isin(matches_with_both))
].copy()

# Same match_id dekh kar har delivery ke saath uska target jodo.
chase_all = chase_all.merge(
    targets[["match_id", "chase_target"]],
    on="match_id",
    how="left",
    validate="many_to_one",
)

print("\nPehli 5 chase deliveries aur unka target:")
columns = ["match_id", "overid", "over_ball_num", "chase_target"]
print(chase_all[columns].head(5).to_string(index=False))

print("Chase deliveries without a target:", chase_all["chase_target"].isna().sum())

# Har delivery par team ko mile runs, extras mila kar.
chase_all["delivery_runs"] = (
    chase_all["runs"]
    + chase_all["extras1_runs"].fillna(0)
    + chase_all["extras_2_runs"].fillna(0)
)

# Har match ka running score alag se jodo.
score_after = chase_all.groupby("match_id")["delivery_runs"].cumsum()

# Current delivery ke runs hatao taaki usse pehle ka score mile.
chase_all["score_before"] = score_after - chase_all["delivery_runs"]

chase_all["runs_needed_before"] = (
    chase_all["chase_target"] - chase_all["score_before"]
)

print("\nPehle 5 matches ki pehli chase delivery:")
columns = ["match_id", "chase_target", "score_before", "runs_needed_before"]
first_deliveries = chase_all.groupby("match_id").head(1)
print(first_deliveries[columns].head(5).to_string(index=False))

# Har chase ke saath uski revised ball limit jodo.
chase_all = chase_all.merge(
    match_details[["match_id", "second_inn_revised_overs"]],
    on="match_id",
    how="left",
    validate="many_to_one",
)

# Revised limit khaali ho toh 120 balls use karo.
chase_all["ball_limit"] = chase_all["second_inn_revised_overs"].fillna(120).astype(int)

# Legal delivery ke liye 1, wide ya no-ball ke liye 0.
chase_all["legal_ball"] = (
    ~chase_all["extras_type"].isin(["wide", "Overstep"])
).astype(int)

# Har match mein legal balls zero se gino.
legal_balls_after = chase_all.groupby("match_id")["legal_ball"].cumsum()
legal_balls_before = legal_balls_after - chase_all["legal_ball"]

chase_all["balls_left_before"] = chase_all["ball_limit"] - legal_balls_before

first_deliveries = chase_all.groupby("match_id").head(1)
columns = ["match_id", "ball_limit", "balls_left_before"]

print("\nPehle 5 matches ki pehli chase delivery:")
print(first_deliveries[columns].head(5).to_string(index=False))

print("\nShortened chases ke examples:")
print(first_deliveries.loc[first_deliveries["ball_limit"] < 120, columns]
      .head(5).to_string(index=False))

balls_left = chase_all["balls_left_before"]

# RRR sirf tab calculate karo jab kam se kam ek ball baaki ho.
chase_all["required_run_rate"] = (
    chase_all["runs_needed_before"] * 6 / balls_left.where(balls_left > 0)
)

columns = [
    "match_id",
    "runs_needed_before",
    "balls_left_before",
    "required_run_rate",
]

print("\nPehli 10 chase deliveries ka required run rate:")
print(chase_all[columns].head(10).round(2).to_string(index=False))

# Wicket giri toh 1, warna 0.
chase_all["wicket_on_delivery"] = (
    chase_all["is_wicket"].astype(str).str.lower().eq("true").astype(int)
)

# Har match ki wickets alag se gino.
wickets_lost_after = chase_all.groupby("match_id")["wicket_on_delivery"].cumsum()

# Current delivery ki wicket hatao, taaki ball se pehle ka count mile.
chase_all["wickets_lost_before"] = (
    wickets_lost_after - chase_all["wicket_on_delivery"]
)
chase_all["wickets_in_hand"] = 10 - chase_all["wickets_lost_before"]

first_deliveries = chase_all.groupby("match_id").head(1)
columns = ["match_id", "wickets_lost_before", "wickets_in_hand"]

print("\nPehle 5 matches ki pehli chase delivery:")
print(first_deliveries[columns].head(5).to_string(index=False))

# Wicket giri toh 1, warna 0.
chase_all["wicket_on_delivery"] = (
    chase_all["is_wicket"].astype(str).str.lower().eq("true").astype(int)
)

# Har match ki wickets alag se gino.
wickets_lost_after = chase_all.groupby("match_id")["wicket_on_delivery"].cumsum()

# Current delivery ki wicket hatao, taaki ball se pehle ka count mile.
chase_all["wickets_lost_before"] = (
    wickets_lost_after - chase_all["wicket_on_delivery"]
)
chase_all["wickets_in_hand"] = 10 - chase_all["wickets_lost_before"]

first_deliveries = chase_all.groupby("match_id").head(1)
columns = ["match_id", "wickets_lost_before", "wickets_in_hand"]

print("\nPehle 5 matches ki pehli chase delivery:")
print(first_deliveries[columns].head(5).to_string(index=False))

pressure_mask = (
    chase_all["balls_left_before"].between(1, 30)
    & (chase_all["required_run_rate"] >= 9)
    & chase_all["wickets_in_hand"].between(1, 5)
)

chase_all["pressure_label"] = "Normal"
chase_all.loc[pressure_mask, "pressure_label"] = "Pressure"

print("\nChase deliveries by label:")
print(chase_all["pressure_label"].value_counts().to_string())

pressure_matches = chase_all.loc[pressure_mask, "match_id"].nunique()
print("\nMatches with at least one pressure delivery:", pressure_matches)

pressure_balls = chase_all.loc[chase_all["pressure_label"] == "Pressure"]

# Batters ke liye striker ke records gino. Wides hata do.
batting_rows = pressure_balls.loc[
    ~pressure_balls["extras_type"].isin(["wide"])
]

batting_samples = (
    batting_rows.groupby(["striker_id", "striker_name"])
    .agg(
        deliveries=("match_id", "size"),
        matches=("match_id", "nunique"),
    )
    .sort_values(["matches", "deliveries"], ascending=False)
)

# Bowlers ke delivery records mein wides aur no-balls bhi rakho.
bowling_samples = (
    pressure_balls.groupby(["bowler_id", "bowler_name"])
    .agg(
        deliveries=("match_id", "size"),
        matches=("match_id", "nunique"),
    )
    .sort_values(["matches", "deliveries"], ascending=False)
)

print("\nBatter pressure samples:")
print(batting_samples.head(5).to_string())

print("\nBowler pressure samples:")
print(bowling_samples.head(5).to_string())

print("\nBatters with 3+ pressure matches:", (batting_samples["matches"] >= 3).sum())
print("Bowlers with 3+ pressure matches:", (bowling_samples["matches"] >= 3).sum())

# Dono labels ke liye chase ki aakhri 30 balls ka data lo.
late_batting = chase_all.loc[
    chase_all["balls_left_before"].between(1, 30)
    & (chase_all["runs_needed_before"] > 0)
    & chase_all["wickets_in_hand"].between(1, 10)
    & ~chase_all["extras_type"].eq("wide")
].copy()

# Har batter ke runs aur balls faced, dono labels ke liye alag gino.
batting_stats = (
    late_batting.groupby(["striker_id", "pressure_label"], as_index=False)
    .agg(
        runs=("runs", "sum"),
        balls_faced=("match_id", "size"),
        matches=("match_id", "nunique"),
    )
)

batting_stats["strike_rate"] = (
    100 * batting_stats["runs"] / batting_stats["balls_faced"]
)

# Sirf un batters ko dikhao jinke paas dono labels ka data hai.
batting_comparison = batting_stats.pivot(
    index="striker_id", columns="pressure_label", values="strike_rate"
).dropna(subset=["Normal", "Pressure"])

batting_comparison["sr_change"] = (
    batting_comparison["Pressure"] - batting_comparison["Normal"]
)

# Player ID ke saath naam bhi dikhao.
player_names = late_batting.drop_duplicates("striker_id").set_index("striker_id")
batting_comparison.insert(0, "player", player_names["striker_name"])

print("\nBatting strike rate comparison:")
print(batting_comparison.head(10).round(2).to_string())

# Check karo ki out hone wala player striker hi tha.
late_batting["striker_dismissed"] = (
    late_batting["wicket_on_delivery"].eq(1)
    & late_batting["dismissed_player_id"].eq(late_batting["striker_id"])
).astype(int)

# Har batter ke Normal aur Pressure stats alag gino.
dismissal_stats = (
    late_batting.groupby(["striker_id", "pressure_label"], as_index=False)
    .agg(
        balls_faced=("match_id", "size"),
        dismissals=("striker_dismissed", "sum"),
    )
)

dismissal_stats["dismissals_per_100"] = (
    100 * dismissal_stats["dismissals"] / dismissal_stats["balls_faced"]
)

# Dono situations ke rates side by side dikhao.
dismissal_comparison = dismissal_stats.pivot(
    index="striker_id",
    columns="pressure_label",
    values="dismissals_per_100",
).rename(columns={
    "Normal": "normal_outs_per_100",
    "Pressure": "pressure_outs_per_100",
})

batting_with_dismissals = batting_comparison.join(dismissal_comparison)

columns = ["player", "sr_change", "normal_outs_per_100", "pressure_outs_per_100"]

print("\nBatting comparison with dismissals:")
print(batting_with_dismissals[columns].head(10).round(2).to_string())

# Pressure aur Normal ke balls aur matches alag nikalo.
pressure_sample = (
    batting_stats.loc[batting_stats["pressure_label"] == "Pressure"]
    .set_index("striker_id")[["balls_faced", "matches"]]
    .rename(columns={"balls_faced": "pressure_balls", "matches": "pressure_matches"})
)

normal_sample = (
    batting_stats.loc[batting_stats["pressure_label"] == "Normal"]
    .set_index("striker_id")[["balls_faced", "matches"]]
    .rename(columns={"balls_faced": "normal_balls", "matches": "normal_matches"})
)

# Player ID se sample counts ko batting comparison ke saath jodo.
batting_with_samples = batting_with_dismissals.join(pressure_sample).join(normal_sample)

eligible_batters = batting_with_samples.loc[
    (batting_with_samples["pressure_balls"] >= 20)
    & (batting_with_samples["pressure_matches"] >= 3)
    & (batting_with_samples["normal_balls"] >= 30)
    & (batting_with_samples["normal_matches"] >= 3)
].copy()

columns = [
    "player", "pressure_balls", "pressure_matches",
    "normal_balls", "normal_matches",
]

print("\nEligible batters:", len(eligible_batters))
print(eligible_batters[columns].head(10).to_string(index=False))

# Positive change ka matlab pressure mein zyada dismissals per 100 balls.
eligible_batters["dismissal_rate_change"] = (
    eligible_batters["pressure_outs_per_100"]
    - eligible_batters["normal_outs_per_100"]
)

eligible_batters["batting_score"] = (
    eligible_batters["sr_change"]
    - 5 * eligible_batters["dismissal_rate_change"]
)

# Sabse bada score pehle. Tie ho toh zyada pressure matches wala pehle.
top_batters = (
    eligible_batters.sort_values(
        ["batting_score", "pressure_matches"],
        ascending=[False, False],
    )
    .head(10)
    .copy()
)

top_batters.insert(0, "rank", range(1, len(top_batters) + 1))

columns = [
    "rank", "player", "batting_score", "sr_change",
    "dismissal_rate_change", "pressure_matches", "pressure_balls",
]

print("\nTrial batting rankings:")
print(top_batters[columns].round(2).to_string(index=False))

# Trial top batters ki pressure deliveries lo.
top_pressure_rows = late_batting.loc[
    late_batting["pressure_label"].eq("Pressure")
    & late_batting["striker_id"].isin(top_batters.index)
]

# Har batter ke runs, balls aur dismissals match-wise gino.
batting_by_match = (
    top_pressure_rows.groupby(["striker_id", "match_id"], as_index=False)
    .agg(
        runs=("runs", "sum"),
        balls=("match_id", "size"),
        dismissals=("striker_dismissed", "sum"),
    )
)

# Step 26 ka wahi dismissal weight, ab har match ke liye.
batting_by_match["match_score"] = (
    100 * (batting_by_match["runs"] - 5 * batting_by_match["dismissals"])
    / batting_by_match["balls"]
)

# Har batter ka normal baseline, usi formula se.
normal_baseline = (
    top_batters["Normal"] - 5 * top_batters["normal_outs_per_100"]
)
batting_by_match["normal_baseline"] = (
    batting_by_match["striker_id"].map(normal_baseline)
)

batting_by_match["improved"] = (
    batting_by_match["match_score"] > batting_by_match["normal_baseline"]
)

consistency = batting_by_match.groupby("striker_id").agg(
    checked_matches=("match_id", "size"),
    improved_matches=("improved", "sum"),
)
consistency["improved_pct"] = (
    100 * consistency["improved_matches"] / consistency["checked_matches"]
)

batting_review = top_batters.join(consistency)
columns = ["rank", "player", "checked_matches", "improved_matches", "improved_pct"]

print("\nBatting consistency check:")
print(batting_review[columns].round(1).to_string(index=False))

# Chase ki aakhri 30 legal balls wali situations lo.
late_bowling = chase_all.loc[
    chase_all["balls_left_before"].between(1, 30)
    & (chase_all["runs_needed_before"] > 0)
    & chase_all["wickets_in_hand"].between(1, 10)
].copy()

# Har bowler ke Normal aur Pressure stats alag gino.
bowling_stats = (
    late_bowling.groupby(["bowler_id", "pressure_label"], as_index=False)
    .agg(
        team_runs=("delivery_runs", "sum"),
        legal_balls=("legal_ball", "sum"),
        matches=("match_id", "nunique"),
    )
)

# Rate tabhi nikalo jab us sample mein legal balls hon.
legal_balls = bowling_stats["legal_balls"]
bowling_stats["team_runs_per_over"] = (
    6 * bowling_stats["team_runs"] / legal_balls.where(legal_balls > 0)
)

# Normal aur Pressure rates ko side by side dikhao.
bowling_comparison = bowling_stats.pivot(
    index="bowler_id",
    columns="pressure_label",
    values="team_runs_per_over",
).dropna(subset=["Normal", "Pressure"])

bowling_comparison["rate_improvement"] = (
    bowling_comparison["Normal"] - bowling_comparison["Pressure"]
)

bowler_names = late_bowling.drop_duplicates("bowler_id").set_index("bowler_id")
bowling_comparison.insert(0, "player", bowler_names["bowler_name"])

print("\nBowling comparison — team runs per over:")
print(bowling_comparison.head(10).round(2).to_string())

# Dismissal labels ko lowercase mein ek jaisa banao.
dismissal = late_bowling["dismissal_type"].fillna("").str.strip().str.lower()

# "caught" se shuru hone wale labels mein caught and bowled bhi cover hoga.
credited_type = (
    dismissal.isin(["bowled", "lbw", "stumped", "hit wicket"])
    | dismissal.str.startswith("caught")
)

late_bowling["bowler_wicket"] = (
    late_bowling["wicket_on_delivery"].eq(1) & credited_type
).astype(int)

# Har bowler ki Normal aur Pressure wickets alag gino.
bowling_wickets = late_bowling.groupby(
    ["bowler_id", "pressure_label"], as_index=False
).agg(
    wickets=("bowler_wicket", "sum"),
    legal_balls=("legal_ball", "sum"),
)

# 24 legal balls = 4 overs. Isse dono samples ek scale par compare honge.
balls_bowled = bowling_wickets["legal_balls"]
bowling_wickets["wickets_per_24"] = (
    24 * bowling_wickets["wickets"] / balls_bowled.where(balls_bowled > 0)
)

wicket_comparison = bowling_wickets.pivot(
    index="bowler_id", columns="pressure_label", values="wickets_per_24"
).rename(columns={
    "Normal": "normal_wickets_per_24",
    "Pressure": "pressure_wickets_per_24",
})

bowling_with_wickets = bowling_comparison.join(wicket_comparison)
bowling_with_wickets["wicket_rate_change"] = (
    bowling_with_wickets["pressure_wickets_per_24"]
    - bowling_with_wickets["normal_wickets_per_24"]
)

columns = [
    "player", "rate_improvement", "normal_wickets_per_24",
    "pressure_wickets_per_24", "wicket_rate_change",
]

print("\nBowling comparison with wickets:")
print(bowling_with_wickets[columns].head(10).round(2).to_string(index=False))

# Un matches ko gino jahan bowler ne kam se kam ek legal ball daali.
bowling_match_counts = (
    late_bowling.loc[late_bowling["legal_ball"].eq(1)]
    .groupby(["bowler_id", "pressure_label"])["match_id"]
    .nunique()
    .unstack(fill_value=0)
    .rename(columns={
        "Pressure": "pressure_matches",
        "Normal": "normal_matches",
    })
)

# Step 28 se har bowler ki legal balls ki ginti lo.
bowling_ball_counts = bowling_stats.pivot(
    index="bowler_id", columns="pressure_label", values="legal_balls"
).rename(columns={
    "Pressure": "pressure_balls",
    "Normal": "normal_balls",
})

# Bowler ID se sample counts ko performance table ke saath jodo.
bowling_with_samples = (
    bowling_with_wickets.join(bowling_ball_counts).join(bowling_match_counts)
)

eligible_bowlers = bowling_with_samples.loc[
    (bowling_with_samples["pressure_balls"] >= 20)
    & (bowling_with_samples["pressure_matches"] >= 3)
    & (bowling_with_samples["normal_balls"] >= 30)
    & (bowling_with_samples["normal_matches"] >= 3)
].copy()

columns = [
    "player", "pressure_balls", "pressure_matches",
    "normal_balls", "normal_matches",
]

print("\nEligible bowlers:", len(eligible_bowlers))
print(eligible_bowlers[columns].head(10).to_string(index=False))

eligible_bowlers["bowling_score"] = (
    eligible_bowlers["rate_improvement"]
    + 1.25 * eligible_bowlers["wicket_rate_change"]
)

# Sabse bada score pehle. Tie ho toh zyada pressure matches wala pehle.
top_bowlers = (
    eligible_bowlers.sort_values(
        ["bowling_score", "pressure_matches"],
        ascending=[False, False],
    )
    .head(10)
    .copy()
)

top_bowlers.insert(0, "rank", range(1, len(top_bowlers) + 1))

columns = [
    "rank", "player", "bowling_score", "rate_improvement",
    "wicket_rate_change", "pressure_matches", "pressure_balls",
]

print("\nTrial bowling rankings:")
print(top_bowlers[columns].round(2).to_string(index=False))

# Trial top bowlers ki pressure deliveries lo.
top_bowling_rows = late_bowling.loc[
    late_bowling["pressure_label"].eq("Pressure")
    & late_bowling["bowler_id"].isin(top_bowlers.index)
]

# Har bowler ke runs, wickets aur legal balls match-wise gino.
bowling_by_match = (
    top_bowling_rows.groupby(["bowler_id", "match_id"], as_index=False)
    .agg(
        team_runs=("delivery_runs", "sum"),
        wickets=("bowler_wicket", "sum"),
        legal_balls=("legal_ball", "sum"),
    )
)

# Per-over score ke liye match mein kam se kam ek legal ball chahiye.
bowling_by_match = bowling_by_match.loc[
    bowling_by_match["legal_balls"] > 0
].copy()

# Kam runs aur zyada wickets se score badhta hai.
bowling_by_match["match_score"] = (
    6 * (5 * bowling_by_match["wickets"] - bowling_by_match["team_runs"])
    / bowling_by_match["legal_balls"]
)

# Normal baseline mein bhi Step 31 ka wahi wicket weight use karo.
normal_bowling_baseline = (
    1.25 * top_bowlers["normal_wickets_per_24"] - top_bowlers["Normal"]
)
bowling_by_match["normal_baseline"] = (
    bowling_by_match["bowler_id"].map(normal_bowling_baseline)
)

bowling_by_match["improved"] = (
    bowling_by_match["match_score"] > bowling_by_match["normal_baseline"]
)

bowling_consistency = bowling_by_match.groupby("bowler_id").agg(
    checked_matches=("match_id", "size"),
    improved_matches=("improved", "sum"),
)
bowling_consistency["improved_pct"] = (
    100 * bowling_consistency["improved_matches"]
    / bowling_consistency["checked_matches"]
)

bowling_review = top_bowlers.join(bowling_consistency)
columns = ["rank", "player", "checked_matches", "improved_matches", "improved_pct"]

print("\nBowling consistency check:")
print(bowling_review[columns].round(1).to_string(index=False))

# Match ID se competition ki details jodo.
competitions = pd.read_csv("DATA/competitions.csv")

match_formats = match_details[["match_id", "comp_id"]].merge(
    competitions[["comp_id", "comp_name", "match_format"]],
    on="comp_id",
    how="left",
    validate="many_to_one",
)

match_formats["format_group"] = "Other"
match_formats.loc[
    match_formats["match_format"].str.strip().str.upper().eq("T20I"),
    "format_group",
] = "T20I"
match_formats.loc[
    match_formats["comp_name"].str.contains(
        r"\bIPL\b|Indian Premier League", case=False, na=False
    ),
    "format_group",
] = "IPL"

format_by_match = match_formats.set_index("match_id")["format_group"]


def format_ranking(rows, player_id, names, group_name, is_batting):
    # Sirf selected format ki deliveries lo.
    sample = rows.loc[rows["match_id"].map(format_by_match).eq(group_name)].copy()

    if is_batting:
        sample["score_value"] = sample["runs"] - 5 * sample["striker_dismissed"]
        sample["counted_ball"] = 1
        scale = 100
    else:
        sample["score_value"] = 5 * sample["bowler_wicket"] - sample["delivery_runs"]
        sample["counted_ball"] = sample["legal_ball"]
        scale = 6

    # Bowler ka match tabhi gino jab usne ek legal ball daali ho.
    sample["counted_match"] = sample["match_id"].where(sample["counted_ball"].eq(1))
    stats = sample.groupby([player_id, "pressure_label"]).agg(
        value=("score_value", "sum"),
        balls=("counted_ball", "sum"),
        matches=("counted_match", "nunique"),
    )
    stats["score"] = scale * stats["value"] / stats["balls"].where(stats["balls"] > 0)

    pressure = stats.xs("Pressure", level="pressure_label") if "Pressure" in sample["pressure_label"].values else stats.iloc[:0].droplevel("pressure_label")
    normal = stats.xs("Normal", level="pressure_label") if "Normal" in sample["pressure_label"].values else stats.iloc[:0].droplevel("pressure_label")

    comparison = pressure.join(normal, lsuffix="_pressure", rsuffix="_normal")
    eligible = comparison.loc[
        (comparison["balls_pressure"] >= 20)
        & (comparison["matches_pressure"] >= 3)
        & (comparison["balls_normal"] >= 30)
        & (comparison["matches_normal"] >= 3)
    ].copy()

    eligible["improvement"] = eligible["score_pressure"] - eligible["score_normal"]
    eligible["player"] = names
    return eligible.sort_values(
        ["improvement", "matches_pressure"], ascending=False
    )[["player", "improvement", "balls_pressure", "matches_pressure"]]


for group_name in ["IPL", "T20I"]:
    batter_ranks = format_ranking(
        late_batting, "striker_id", player_names["striker_name"],
        group_name, is_batting=True,
    )
    bowler_ranks = format_ranking(
        late_bowling, "bowler_id", bowler_names["bowler_name"],
        group_name, is_batting=False,
    )

    print(f"\n{group_name} — eligible batters: {len(batter_ranks)}")
    print(batter_ranks.head(10).round(2).to_string(index=False))

    print(f"\n{group_name} — eligible bowlers: {len(bowler_ranks)}")
    print(bowler_ranks.head(10).round(2).to_string(index=False))

    # Step 26 aur Step 31 ki top-10 lists ke player IDs.
original_batters = set(top_batters.index)
original_bowlers = set(top_bowlers.index)

print("\nTop-10 players retained when wicket weight changes:")

for wicket_weight in [3, 5, 7]:
    # Batting mein dismissal ka penalty lagao.
    batting_trial = eligible_batters.assign(
        trial_score=(
            eligible_batters["sr_change"]
            - wicket_weight * eligible_batters["dismissal_rate_change"]
        )
    )
    batting_trial = batting_trial.sort_values(
        ["trial_score", "pressure_matches"], ascending=False
    ).head(10)

    # Bowling wickets ka rate 4 overs ka hai.
    # Per-over score ke liye wicket weight ko 4 se divide karo.
    bowling_trial = eligible_bowlers.assign(
        trial_score=(
            eligible_bowlers["rate_improvement"]
            + (wicket_weight / 4) * eligible_bowlers["wicket_rate_change"]
        )
    )
    bowling_trial = bowling_trial.sort_values(
        ["trial_score", "pressure_matches"], ascending=False
    ).head(10)

    batters_retained = len(original_batters.intersection(batting_trial.index))
    bowlers_retained = len(original_bowlers.intersection(bowling_trial.index))

    print(
        f"Weight {wicket_weight} | "
        f"Batters: {batters_retained}/{len(original_batters)} | "
        f"Bowlers: {bowlers_retained}/{len(original_bowlers)}"
    )

    from pathlib import Path

# Project folder ke andar RESULTS naam ka folder banao.
results_folder = Path("RESULTS")
results_folder.mkdir(exist_ok=True)

# Row number ki jagah player ID ko bhi CSV mein save karo.
batting_review.round(2).to_csv(
    results_folder / "top_10_batters.csv", index_label="striker_id"
)
bowling_review.round(2).to_csv(
    results_folder / "top_10_bowlers.csv", index_label="bowler_id"
)

print("\nBatters saved:", len(batting_review))
print("Bowlers saved:", len(bowling_review))
print("Results folder:", results_folder.resolve())