"""
visualize_reasoning_v2.py
=========================
Module trực quan hóa đồ thị suy luận thế hệ mới (V2):
- Hiển thị phân cụm DBSCAN theo bảng màu độc lập từng cụm.
- Làm nổi bật các nút và cạnh CẦU NỐI ĐA BƯỚC NHẢY (Multi-hop Bridge Paths) giữa các cụm.
- Đánh dấu nổi bật các điều khoản Ngoại lệ (Exceptions / Notwithstanding).
- Bảng tóm tắt hiển thị cấu trúc suy luận phân tầng: Cụm -> Cầu nối -> Ngoại lệ.
"""

import os
import sys
import json
import webbrowser

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")


CLUSTER_COLORS = [
    {"bg": "#2b6cb0", "border": "#1a365d", "name": "Cụm 0 (Chủ đề chính A)"},
    {"bg": "#805ad5", "border": "#44337a", "name": "Cụm 1 (Chủ đề chính B)"},
    {"bg": "#2c7a7b", "border": "#234e52", "name": "Cụm 2 (Chủ đề chính C)"},
    {"bg": "#c05621", "border": "#7b341e", "name": "Cụm 3 (Chủ đề chính D)"},
]


def generate_reasoning_html_v2(retrieval_res: dict, output_file: str = "reasoning_graph_v2.html") -> str:
    query = retrieval_res.get("query", "")
    clusters = retrieval_res.get("clusters", {})
    noise_nodes = retrieval_res.get("noise_nodes", [])
    selected = retrieval_res.get("selected_nodes", [])
    exceptions = retrieval_res.get("exceptions", [])
    edges = retrieval_res.get("edges", [])
    bridge_paths = retrieval_res.get("bridge_paths", [])
    stats = retrieval_res.get("stats", {})

    # Map node_id -> cluster_id
    node_to_cluster = {}
    for cid, cdata in clusters.items():
        for n in cdata.get("nodes", []):
            node_to_cluster[n["node_id"]] = cid

    # Tập hợp tất cả các nodes hiển thị
    all_display_nodes = {}
    for item in selected:
        all_display_nodes[item["node_id"]] = item

    for ex in exceptions:
        for nid in [ex.get("source_id"), ex.get("target_id")]:
            if nid and nid not in all_display_nodes:
                all_display_nodes[nid] = {
                    "node_id": nid,
                    "is_exception": True,
                    "is_seed": False,
                    "is_bridge": False,
                    "score": 0.5,
                    "node_data": {"ma": nid, "loai": "Regulation", "text": ex.get("trich", "")},
                    "breadcrumb": "",
                }

    vis_nodes = []
    node_id_map = {}

    for nid, item in all_display_nodes.items():
        nd = item.get("node_data") or {}
        ma = nd.get("ma") or nid
        loai = nd.get("loai") or ""
        tieu_de = nd.get("tieu_de") or ""
        raw_text = nd.get("text") or ""
        clean_text = " ".join(raw_text.replace("\r", " ").replace("\n", " ").split())
        bcrumb = " ".join((item.get("breadcrumb") or "").replace("\r", " ").replace("\n", " ").split())

        is_exc = item.get("is_exception", False)
        is_bridge = item.get("is_bridge", False)
        is_seed = item.get("is_seed", False)
        cid = item.get("cluster_id", node_to_cluster.get(nid, -1))

        if is_exc:
            bg_color = "#e53e3e"
            border_color = "#9b2c2c"
            font_color = "#ffffff"
            category_tag = "[NGOẠI LỆ]"
        elif is_bridge:
            bg_color = "#d69e2e"
            border_color = "#b7791f"
            font_color = "#1a202c"
            category_tag = "[CẦU NỐI MULTI-HOP]"
        elif is_seed:
            color_scheme = CLUSTER_COLORS[cid % len(CLUSTER_COLORS)] if cid >= 0 else {"bg": "#3182ce", "border": "#2b6cb0"}
            bg_color = color_scheme["bg"]
            border_color = color_scheme["border"]
            font_color = "#ffffff"
            category_tag = f"[CỤM {cid} - SEED]" if cid >= 0 else "[SEED]"
        else:
            bg_color = "#38a169"
            border_color = "#276749"
            font_color = "#ffffff"
            category_tag = "[LIÊN KẾT LOGIC]"

        vis_nodes.append({
            "id": nid,
            "label": f"{ma}\n{category_tag}",
            "title": f"Click xem chi tiết: {ma}",
            "color": {
                "background": bg_color,
                "border": border_color,
                "highlight": {"background": "#ecc94b", "border": "#d69e2e"},
            },
            "font": {"color": font_color, "size": 13, "face": "Segoe UI, sans-serif"},
            "shape": "box",
            "margin": 10,
            "custom_data": {
                "ma": ma,
                "loai": loai,
                "tieu_de": tieu_de,
                "breadcrumb": bcrumb,
                "text": clean_text,
                "tag": category_tag,
                "cluster": f"Cụm {cid}" if cid >= 0 else "Ngoại lai / Logic",
                "score": f"{item.get('score', 0):.4f}",
            },
        })
        node_id_map[nid] = True

    # Chuẩn bị Edges
    vis_edges = []
    edge_seen = set()

    for e in edges:
        s = e.get("start")
        t = e.get("end")
        rel_type = e.get("type", "LIEN_KET")
        is_bridge = e.get("is_bridge", False)

        if s in node_id_map and t in node_id_map:
            edge_key = (s, rel_type, t)
            if edge_key not in edge_seen:
                edge_seen.add(edge_key)
                props = e.get("props") or {}
                cum = props.get("cum_phap_ly", "")

                if rel_type in ("NGOAI_LE", "BAT_CHAP"):
                    e_color = "#e53e3e"
                    e_width = 3.5
                    e_dashes = True
                elif is_bridge:
                    e_color = "#d69e2e"
                    e_width = 3.0
                    e_dashes = [5, 5]
                elif rel_type in ("PHU_THUOC", "TUAN_THU", "THAY_THE_BOI"):
                    e_color = "#805ad5"
                    e_width = 2.0
                    e_dashes = False
                else:
                    e_color = "#718096"
                    e_width = 1.5
                    e_dashes = False

                label_text = rel_type
                if is_bridge:
                    label_text = f"BRIDGE: {rel_type}"
                if cum:
                    label_text += f"\n('{cum}')"

                vis_edges.append({
                    "from": s,
                    "to": t,
                    "label": label_text,
                    "arrows": "to",
                    "color": {"color": e_color, "highlight": "#ecc94b"},
                    "font": {"size": 11, "align": "horizontal", "color": "#cbd5e1"},
                    "width": e_width,
                    "dashes": e_dashes,
                })

    # Tổng hợp phân tích suy luận đa tầng
    summary_bullets = []

    # 1. Cụm DBSCAN
    num_clusters = len(clusters)
    summary_bullets.append(
        f"DBSCAN tự động phân tách câu hỏi thành <b>{num_clusters} cụm chủ đề ngữ nghĩa độc lập</b> "
        f"và lọc bỏ <b>{len(noise_nodes)} điểm nhiễu/ngoại lai</b>."
    )
    for cid, cdata in clusters.items():
        summary_bullets.append(
            f"<b>Cụm {cid}:</b> Hạt nhân là <code>{cdata['core_node_id']}</code> "
            f"({cdata['size']} điều khoản liên quan, độ tương đồng {cdata['top_sim']:.4f})."
        )

    # 2. Cầu nối liên cụm
    if bridge_paths:
        for bp in bridge_paths:
            summary_bullets.append(
                f"<b>Bắc cầu đa bước nhảy (Multi-Hop Bridge):</b> Tìm thấy chuỗi suy luận nối "
                f"Cụm {bp['from_cluster']} (<code>{bp['from_node']}</code>) &harr; "
                f"Cụm {bp['to_cluster']} (<code>{bp['to_node']}</code>) qua {bp['length']} bước nhảy."
            )
    else:
        summary_bullets.append("Các cụm hoạt động độc lập hoặc suy luận hội tụ tại cùng một phân cấp.")

    # 3. Ngoại lệ
    if exceptions:
        for ex in exceptions:
            trich_snippet = " ".join((ex.get("trich") or "").replace("\r", " ").replace("\n", " ").split())[:120]
            summary_bullets.append(
                f"<b style='color:#f87171'>Phát hiện ngoại lệ [{ex.get('edge_type')}]:</b> "
                f"<code>{ex.get('source_id')}</code> loại trừ/sửa đổi <code>{ex.get('target_id')}</code> "
                f"khi có điều kiện: \"<i>{trich_snippet}...</i>\""
            )
    else:
        summary_bullets.append("Không ghi nhận điều khoản ngoại lệ loại trừ trực tiếp.")

    summary_html = "".join(f"<li style='margin-bottom:8px;'>{b}</li>" for b in summary_bullets)

    html_content = f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8">
  <title>V2 TRỰC QUAN HÓA SUY LUẬN ĐỒ THỊ - DBSCAN & MULTI-HOP (FIA F1)</title>
  <script type="text/javascript" src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background-color: #0b1329;
      color: #e2e8f0;
      height: 100vh;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }}
    header {{
      background: #111d3d;
      border-bottom: 1px solid #1e293b;
      padding: 12px 20px;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }}
    header h1 {{
      font-size: 16px;
      font-weight: 700;
      letter-spacing: 0.5px;
      color: #38bdf8;
    }}
    .badges {{
      display: flex;
      gap: 10px;
    }}
    .badge {{
      background: #1e293b;
      padding: 4px 10px;
      border-radius: 6px;
      font-size: 12px;
      color: #94a3b8;
      border: 1px solid #334155;
    }}
    .badge b {{ color: #f1f5f9; }}
    .badge.active-badge {{
      background: #0284c7;
      color: #ffffff;
      border-color: #38bdf8;
    }}
    .container {{
      flex: 1;
      display: flex;
      position: relative;
      overflow: hidden;
    }}
    #sidebar {{
      width: 420px;
      background: #0f172a;
      border-right: 1px solid #1e293b;
      overflow-y: auto;
      padding: 16px;
      display: flex;
      flex-direction: column;
      gap: 16px;
    }}
    #network {{
      flex: 1;
      height: 100%;
      background: radial-gradient(circle at center, #131d3b 0%, #080d1d 100%);
    }}
    .panel-box {{
      background: #17233f;
      border-radius: 8px;
      padding: 14px;
      border: 1px solid #233358;
    }}
    .panel-box h3 {{
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.8px;
      color: #94a3b8;
      margin-bottom: 8px;
    }}
    .query-text {{
      font-size: 13px;
      font-style: italic;
      color: #cbd5e1;
      line-height: 1.5;
    }}
    .summary-list {{
      list-style-type: disc;
      padding-left: 18px;
      font-size: 12.5px;
      line-height: 1.6;
      color: #cbd5e1;
    }}
    .legend-row {{
      display: flex;
      align-items: center;
      gap: 8px;
      margin-bottom: 6px;
      font-size: 12px;
    }}
    .color-dot {{
      width: 14px;
      height: 14px;
      border-radius: 3px;
      flex-shrink: 0;
    }}
    #node-details {{
      background: #151f38;
      border-left: 3px solid #38bdf8;
      padding: 12px;
      border-radius: 4px;
      font-size: 12px;
      line-height: 1.5;
    }}
    #node-details h4 {{
      font-size: 14px;
      color: #38bdf8;
      margin-bottom: 6px;
    }}
  </style>
</head>
<body>
  <header>
    <h1>V2: DBSCAN CLUSTER-GUIDED MULTI-HOP REASONING</h1>
    <div class="badges">
      <div class="badge">Thời gian: <b>{stats.get('execution_time_seconds', 0)}s</b></div>
      <div class="badge active-badge">Cụm DBSCAN: <b>{stats.get('num_clusters', 0)}</b></div>
      <div class="badge">Nhiễu lọc: <b>{stats.get('num_noise', 0)}</b></div>
      <div class="badge">Cầu nối Multi-Hop: <b>{stats.get('num_bridge_paths', 0)}</b></div>
      <div class="badge">Ngoại lệ: <b>{stats.get('num_exceptions', 0)}</b></div>
      <div class="badge">Nút hiển thị: <b>{len(vis_nodes)}</b></div>
    </div>
  </header>

  <div class="container">
    <div id="sidebar">
      <div class="panel-box">
        <h3>Câu hỏi tra cứu</h3>
        <div class="query-text">"{query}"</div>
      </div>

      <div class="panel-box">
        <h3>Phân tích suy luận đa tầng V2</h3>
        <ul class="summary-list">
          {summary_html}
        </ul>
      </div>

      <div class="panel-box">
        <h3>Chú giải màu sắc</h3>
        <div class="legend-row">
          <div class="color-dot" style="background:#e53e3e;"></div>
          <span>[NGOẠI LỆ] Điều khoản ngoại lệ / Bất chấp</span>
        </div>
        <div class="legend-row">
          <div class="color-dot" style="background:#d69e2e;"></div>
          <span>[CẦU NỐI MULTI-HOP] Nút bắc cầu logic giữa các cụm</span>
        </div>
        <div class="legend-row">
          <div class="color-dot" style="background:#2b6cb0;"></div>
          <span>[CỤM 0] Hạt giống chủ đề 0 (DBSCAN)</span>
        </div>
        <div class="legend-row">
          <div class="color-dot" style="background:#805ad5;"></div>
          <span>[CỤM 1] Hạt giống chủ đề 1 (DBSCAN)</span>
        </div>
        <div class="legend-row">
          <div class="color-dot" style="background:#38a169;"></div>
          <span>[LIÊN KẾT LOGIC] Mở rộng 1-3 bước nhảy</span>
        </div>
      </div>

      <div class="panel-box">
        <h3>Chi tiết điều khoản</h3>
        <div id="node-details">
          <i>Nhấp vào một nút trên đồ thị để xem chi tiết điều khoản và vị trí phân cấp...</i>
        </div>
      </div>
    </div>

    <div id="network"></div>
  </div>

  <script type="text/javascript">
    const nodes = new vis.DataSet({json.dumps(vis_nodes, ensure_ascii=False)});
    const edges = new vis.DataSet({json.dumps(vis_edges, ensure_ascii=False)});

    const container = document.getElementById('network');
    const data = {{ nodes: nodes, edges: edges }};
    const options = {{
      physics: {{
        solver: 'forceAtlas2Based',
        forceAtlas2Based: {{
          gravitationalConstant: -70,
          centralGravity: 0.015,
          springLength: 130,
          springConstant: 0.08,
          damping: 0.8
        }},
        maxVelocity: 50,
        minVelocity: 0.1,
        stabilization: {{ iterations: 150 }}
      }},
      interaction: {{ hover: true, tooltipDelay: 100 }}
    }};

    const network = new vis.Network(container, data, options);

    network.on("click", function(params) {{
      if (params.nodes.length > 0) {{
        const nodeId = params.nodes[0];
        const nodeObj = nodes.get(nodeId);
        if (nodeObj && nodeObj.custom_data) {{
          const cd = nodeObj.custom_data;
          document.getElementById('node-details').innerHTML = `
            <h4>${{cd.ma}}</h4>
            <p><b>Phân loại:</b> ${{cd.tag}} | <b>Cụm:</b> ${{cd.cluster}}</p>
            <p><b>Điểm:</b> ${{cd.score}}</p>
            <p><b>Phân cấp:</b> ${{cd.breadcrumb || 'N/A'}}</p>
            <hr style="border:0; border-top:1px solid #2d3748; margin:8px 0;">
            <p style="font-size:11.5px; color:#e2e8f0;">${{cd.text || 'Không có nội dung chi tiết'}}</p>
          `;
        }}
      }}
    }});
  </script>
</body>
</html>
"""

    with open(output_file, "w", encoding="utf-8") as f:
        f.write(html_content)

    return output_file
