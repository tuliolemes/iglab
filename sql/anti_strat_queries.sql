-- Anti-Strat: Zonas de maior vulnerabilidade e agressividade nos primeiros 30s do round
WITH early_engagements AS (
    SELECT
        k.match_id,
        k.map_name,
        k.round_num,
        k.round_time_sec,
        k.is_first_kill,
        r.winner_side,
        CASE WHEN k.attacker_team = 'FURIA' THEN 'KILL' ELSE 'DEATH' END AS outcome,
        CASE WHEN k.attacker_team = 'FURIA' THEN k.attacker_name ELSE k.victim_name END AS player_name,
        CASE WHEN k.attacker_team = 'FURIA' THEN k.attacker_side ELSE k.victim_side END AS team_side,
        CASE WHEN k.attacker_team = 'FURIA' THEN k.attacker_x ELSE k.victim_x END AS x,
        CASE WHEN k.attacker_team = 'FURIA' THEN k.attacker_y ELSE k.victim_y END AS y,
        k.weapon
    FROM kills k
    JOIN rounds r
      ON k.match_id = r.match_id
     AND k.round_num = r.round_num
    WHERE k.round_time_sec BETWEEN 0 AND 30
      AND (k.attacker_team = 'FURIA' OR k.victim_team = 'FURIA')
),
zoned AS (
    SELECT
        *,
        CAST(ROUND(x / 250.0) * 250 AS INTEGER) AS zone_x,
        CAST(ROUND(y / 250.0) * 250 AS INTEGER) AS zone_y
    FROM early_engagements
)
SELECT
    map_name,
    team_side,
    zone_x,
    zone_y,
    COUNT(*) AS total_early_duels,
    COUNT(*) FILTER (WHERE outcome = 'KILL') AS early_kills,
    COUNT(*) FILTER (WHERE outcome = 'DEATH') AS early_deaths,
    COUNT(*) FILTER (WHERE is_first_kill AND outcome = 'DEATH') AS first_deaths_in_zone,
    ROUND(100.0 * COUNT(*) FILTER (WHERE outcome = 'KILL') / COUNT(*), 1) AS duel_win_rate_pct,
    ROUND(100.0 * COUNT(*) FILTER (WHERE winner_side = team_side) / COUNT(*), 1) AS round_win_rate_pct,
    ROUND(AVG(round_time_sec), 1) AS avg_engagement_sec,
    LIST(DISTINCT player_name) AS players_involved
FROM zoned
GROUP BY map_name, team_side, zone_x, zone_y
HAVING COUNT(*) >= 2
ORDER BY early_deaths DESC, total_early_duels DESC
LIMIT 15;
