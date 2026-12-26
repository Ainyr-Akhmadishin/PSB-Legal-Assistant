def fuse(lexical: list[dict], semantic: list[dict]) -> list[dict]:
    scores = {}

    for rank, item in enumerate(lexical):
        scores[item['id']] = scores.get(item['id'], 0.0) + 1.2 / (60 + rank + 1)

    for rank, item in enumerate(semantic):
        scores[item['id']] = scores.get(item['id'], 0.0) + 1.0 / (60 + rank + 1)


    result = [{"id": point_id, "score": score} for point_id, score in scores.items()]
    result.sort(key=lambda item: item["score"], reverse = True )

    return result