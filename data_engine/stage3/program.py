"""带对象依赖的受限表达式解释器；不执行 Python 字符串。"""

from __future__ import annotations


def object_index(scene):
    objects = scene["objects"]
    indexed = {obj["id"]: obj for obj in objects}
    if not objects or len(indexed) != len(objects):
        raise ValueError("Objects must have unique IDs")
    return indexed


#就是先序遍历program这表达棵树
def nodes(program):
    yield program
    for value in program.values():
        if isinstance(value, dict) and "op" in value:
            yield from nodes(value)     #就是依次交出该节点往下的节点


def execute(scene, program=None):
    index = object_index(scene)

    #depth 表示当前递归到了第几层，也就是当前节点在计算程序中的嵌套深度
    def visit(node, depth=0):
        if depth > 30:
            raise ValueError("Program nesting exceeds limit")
        op = node["op"]

        #第一次调用不会走这个if
        if op in ("object", "read", "line_total"):
            obj = index[node["id"]]
            value = obj["id"]
            if op == "read":
                if obj["kind"] not in ("number", "angle") or type(obj["value"]) is not int:
                    raise ValueError("read expects a visible integer")
                value = obj["value"]
            elif op == "line_total":
                if obj["kind"] != "line":
                    raise ValueError("line_total expects a straight line")
                value = 180
            return value, {obj["id"]}


        if op == "count":
            region = index[node["region"]] if node.get("region") else None
            if region is not None and region["kind"] != "region":
                raise ValueError("count region must be a visible region")
            found = set()
            for obj in index.values():
                if obj["kind"] != "shape" or any(obj[k] != node[k] for k in ("color", "shape")):
                    continue
                if region:
                    x0, y0, x1, y1 = region["bbox"]
                    x, y = obj["position"]
                    if not (x0 < x < x1 and y0 < y < y1):
                        continue
                found.add(obj["id"])
            return len(found), found | ({region["id"]} if region else set())
        if op == "neighbor":
            anchor_id, evidence = visit(node["anchor"], depth + 1)
            x, y = index[anchor_id]["position"]
            candidates = []
            direction = node["direction"]
            if direction not in ("left", "right", "above", "below"):
                raise ValueError("Unknown neighbor direction")
            for obj in index.values():
                if obj["kind"] != "shape" or obj["id"] == anchor_id:
                    continue
                dx, dy = obj["position"][0] - x, obj["position"][1] - y
                eligible = {"left": dy == 0 and dx < 0, "right": dy == 0 and dx > 0,
                            "above": dx == 0 and dy < 0, "below": dx == 0 and dy > 0}[direction]
                if eligible:
                    candidates.append((abs(dx) + abs(dy), obj["id"]))
            candidates.sort()
            if not candidates or (len(candidates) > 1 and candidates[0][0] == candidates[1][0]):
                raise ValueError("Neighbor is missing or ambiguous")
            selected = candidates[0][1]
            return selected, evidence | {selected}
        if op in ("add", "sub", "mul", "direction"):
            left, first = visit(node["left"], depth + 1)
            right, second = visit(node["right"], depth + 1)
            if op == "direction":
                dx = index[left]["position"][0] - index[right]["position"][0]
                dy = index[left]["position"][1] - index[right]["position"][1]
                if dx and dy == 0:
                    value = "right" if dx > 0 else "left"
                elif dy and dx == 0:
                    value = "below" if dy > 0 else "above"
                else:
                    raise ValueError("Final spatial relation is coincident or diagonal")
            else:
                if type(left) is not int or type(right) is not int:
                    raise ValueError("Arithmetic requires integers")
                value = left + right if op == "add" else left - right if op == "sub" else left * right
            return value, first | second
        raise ValueError(f"Unsupported operation: {op}")

    value, evidence = visit(program or scene["program"])
    return str(value), sorted(evidence)


def binary(op, left, right):
    return {"op": op, "left": left, "right": right}


def sum_nodes(items):
    result = items[0]
    for item in items[1:]:
        result = binary("add", result, item)
    return result
