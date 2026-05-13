
def simulate_dual_search_logic(face_hits, body_hits, face_threshold, body_threshold):
    """
    Simulates the logic implemented in dual_search.py
    
    face_hits: list of tuples (user_id, score)
    body_hits: list of tuples (user_id, score)
    """
    # 1. Filter by threshold (already done in input for simplicity, but let's be explicit)
    face_hits = [(uid, score) for uid, score in face_hits if score >= face_threshold]
    body_hits = [(uid, score) for uid, score in body_hits if score >= body_threshold]

    # 2. Decision Logic
    top_face_user = face_hits[0][0] if face_hits else None
    top_body_user = body_hits[0][0] if body_hits else None
    
    match_user_id = None
    if top_face_user:
        match_user_id = top_face_user
    elif top_body_user:
        match_user_id = top_body_user
        
    # 3. Collect all points for match_user_id
    final_points = []
    if match_user_id:
        for user_id, score in face_hits:
            if user_id == match_user_id:
                final_points.append({"user_id": user_id, "prob": score, "type": "face"})
        for user_id, score in body_hits:
            if user_id == match_user_id:
                final_points.append({"user_id": user_id, "prob": score, "type": "body"})
        
    return match_user_id, {match_user_id: final_points} if match_user_id else {}

def test_cases():
    face_threshold = 0.6
    body_threshold = 0.5
    
    print("Running test cases for Dual Search (Multi-Point) Prioritization Logic...\n")
    
    # Case 1: Both pass, same ID A. Face point F1, Body point B1.
    # Expected: {"A": [{"user_id": "A", "prob": 0.7, "type": "face"}, {"user_id": "A", "prob": 0.8, "type": "body"}]}
    match, results = simulate_dual_search_logic([("A", 0.7)], [("A", 0.8)], face_threshold, body_threshold)
    print(f"CASE 1 (Both pass, same ID): match={match}, results={results}")
    assert match == "A"
    assert len(results["A"]) == 2
    
    # Case 2: Both pass, different IDs. Face: Y, Body: X.
    # Expected: {"Y": [{"user_id": "Y", "prob": 0.7, "type": "face"}]}
    match, results = simulate_dual_search_logic([("Y", 0.7)], [("X", 0.9)], face_threshold, body_threshold)
    print(f"CASE 2 (Both pass, different IDs): match={match}, results={results}")
    assert match == "Y"
    assert len(results["Y"]) == 1
    assert results["Y"][0]["type"] == "face"
    
    # Case 3: Only Face passes
    match, results = simulate_dual_search_logic([("Y", 0.7)], [("X", 0.4)], face_threshold, body_threshold)
    print(f"CASE 3 (Only Face passes): match={match}, results={results}")
    assert match == "Y"
    
    # Case 4: Only Body passes
    match, results = simulate_dual_search_logic([("Y", 0.5)], [("X", 0.9)], face_threshold, body_threshold)
    print(f"CASE 4 (Only Body passes): match={match}, results={results}")
    assert match == "X"
    
    # Case 5: Complex overlap. Face has Y and X. Body has X and Y.
    # Face: [Y (0.7), X (0.61)], Body: [X (0.9), Y (0.55)]
    # Top Face is Y. So identify as Y.
    # Points of Y: Face(0.7) and Body(0.55).
    match, results = simulate_dual_search_logic([("Y", 0.7), ("X", 0.61)], [("X", 0.9), ("Y", 0.55)], face_threshold, body_threshold)
    print(f"CASE 5 (Complex overlap): match={match}, results={results}")
    assert match == "Y"
    assert len(results["Y"]) == 2
    
    print("\nAll test cases passed!")

if __name__ == "__main__":
    test_cases()
