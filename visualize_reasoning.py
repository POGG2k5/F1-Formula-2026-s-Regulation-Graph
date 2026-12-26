import os
import sys
import json
import webbrowser

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

from graph_retriever import GraphRetriever


def generate_reasoning_html(retrieval_res: dict, output_file: str = "reasoning_graph.html") -> str:
    """
    Sinh file HTML truc quan hoa cau tra loi va do thi suy luan.
    Khong su dung bat ky icon/emoji nao.
    """
    query = retrieval_res.get("query", "")
    seeds = retrieval_res.get("seed_nodes", [])
    selected = retrieval_res.get("selected_nodes", [])
    exceptions = retrieval_res.get("exceptions", [])
    edges = retrieval_res.get("edges", [])
    stats = retrieval_res.get("stats", {})

    # 1. Chuan bi Nodes cho Vis.js
    vis_nodes = []
    node_id_map = {}
    selected_ids = {n["node_id"] for n in selected}

    # Gom tat ca cac node co mat trong selected hoac exceptions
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
                    "score": 0.5,
                    "node_data": {"ma": nid, "loai": "Regulation", "text": ex.get("trich", "")},
                    "breadcrumb": ""
                }

    for nid, item in all_display_nodes.items():
        nd = item.get("node_data") or {}
        ma = nd.get("ma") or nid
        loai = nd.get("loai") or ""
        tieu_de = nd.get("tieu_de") or ""
        raw_text = nd.get("text") or ""
        clean_text = " ".join(raw_text.replace("\r", " ").replace("\n", " ").split())
        bcrumb = " ".join((item.get("breadcrumb") or "").replace("\r", " ").replace("\n", " ").split())

        is_exc = item.get("is_exception", False)
        is_seed = item.get("is_seed", False)

        # Mau sac the hien ban chat phap ly
        if is_exc:
            bg_color = "#e53e3e"  # Do canh bao cho Ngoai le
            border_color = "#9b2c2c"
            font_color = "#ffffff"
            category_tag = "[NGOAI LE]"
        elif is_seed:
            bg_color = "#3182ce"  # Xanh duong cho Seed tu Vector Search
            border_color = "#2b6cb0"
            font_color = "#ffffff"
            category_tag = "[SEED]"
        else:
            bg_color = "#38a169"  # Xanh la cho Logic Neighbor
            border_color = "#276749"
            font_color = "#ffffff"
            category_tag = "[LIEN KET LOGIC]"

        vis_nodes.append({
            "id": nid,
            "label": f"{ma}\n{category_tag}",
            "title": f"Click de xem chi tiet: {ma}",
            "color": {
                "background": bg_color,
                "border": border_color,
                "highlight": {"background": "#d69e2e", "border": "#b7791f"},
            },
            "font": {"color": font_color, "size": 13, "face": "Segoe UI, sans-serif"},
            "shape": "box",
            "margin": 10,
            # Du lieu phu de hien thi khi click
            "custom_data": {
                "ma": ma,
                "loai": loai,
                "tieu_de": tieu_de,
                "breadcrumb": bcrumb,
                "text": clean_text,
                "tag": category_tag,
                "score": f"{item.get('score', 0):.4f}"
            }
        })
        node_id_map[nid] = True

    # 2. Chuan bi Edges cho Vis.js
    vis_edges = []
    edge_seen = set()

    # Them cac canh giua cac nodes duoc hien thi
    for e in edges:
        s = e.get("start")
        t = e.get("end")
        rel_type = e.get("type", "LIEN_KET")
        if s in node_id_map and t in node_id_map:
            edge_key = (s, rel_type, t)
            if edge_key not in edge_seen:
                edge_seen.add(edge_key)
                props = e.get("props") or {}
                cum = props.get("cum_phap_ly", "")

                # Dinh dang mau canh
                if rel_type in ("NGOAI_LE", "BAT_CHAP"):
                    e_color = "#e53e3e"
                    e_width = 3
                    e_dashes = True
                elif rel_type in ("PHU_THUOC", "TUAN_THU", "YEU_CAU_BOI"):
                    e_color = "#805ad5"
                    e_width = 2
                    e_dashes = False
                else:
                    e_color = "#718096"
                    e_width = 1.5
                    e_dashes = False

                label_text = rel_type
                if cum:
                    label_text += f"\n('{cum}')"

                vis_edges.append({
                    "from": s,
                    "to": t,
                    "label": label_text,
                    "arrows": "to",
                    "color": {"color": e_color, "highlight": "#d69e2e"},
                    "font": {"size": 11, "align": "horizontal", "color": "#a0aec0"},
                    "width": e_width,
                    "dashes": e_dashes,
                })

    # 3. Tong hop cau tra loi phap ly (Executive Summary)
    summary_bullets = []
    if seeds:
        seed_mas = [s.get("tieu_de") or s["node_id"] for s in seeds[:2]]
        summary_bullets.append(f"Quy dinh goc tap trung tai: {', '.join(seed_mas)}.")

    if exceptions:
        for ex in exceptions:
            trich_snippet = " ".join((ex.get("trich") or "").replace("\r", " ").replace("\n", " ").split())[:130]
            summary_bullets.append(
                f"Phat hien dieu khoan ngoai le [{ex.get('edge_type')}]: "
                f"{ex.get('source_id')} loai tru hoac sua doi {ex.get('target_id')} "
                f"khi co dieu kien \"{ex.get('cum_phap_ly', 'ngoai le')}\" ({trich_snippet}...)."
            )
    else:
        summary_bullets.append("Khong ghi nhan dieu khoan ngoai le loai tru truc tiep trong pham vi cau hoi.")

    summary_html = "".join(f"<li>{b}</li>" for b in summary_bullets)

    # 4. Tao ma nguon HTML tuong tac
    html_content = f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8">
  <title>Truc Quan Hoa Suy Luan Do Thi - FIA F1 Regulations</title>
  <script type="text/javascript" src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
  <style>
    * {{
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background-color: #0f172a;
      color: #e2e8f0;
      display: flex;
      flex-direction: column;
      height: 100vh;
      overflow: hidden;
    }}
    header {{
      background-color: #1e293b;
      padding: 12px 24px;
      border-bottom: 1px solid #334155;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }}
    header h1 {{
      font-size: 18px;
      font-weight: 600;
      color: #f8fafc;
      letter-spacing: 0.5px;
    }}
    .stats-bar {{
      display: flex;
      gap: 16px;
      font-size: 13px;
    }}
    .stat-pill {{
      background: #334155;
      padding: 4px 10px;
      border-radius: 4px;
      color: #cbd5e1;
    }}
    .stat-pill strong {{
      color: #38bdf8;
    }}
    .container {{
      display: flex;
      flex: 1;
      overflow: hidden;
    }}
    /* Panel ben trai: Cau tra loi va thong tin chi tiet */
    .left-panel {{
      width: 420px;
      background-color: #1e293b;
      border-right: 1px solid #334155;
      display: flex;
      flex-direction: column;
      overflow-y: auto;
    }}
    .section-card {{
      padding: 18px;
      border-bottom: 1px solid #334155;
    }}
    .section-title {{
      font-size: 12px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 1px;
      color: #94a3b8;
      margin-bottom: 10px;
    }}
    .query-box {{
      font-size: 15px;
      font-weight: 500;
      color: #f1f5f9;
      line-height: 1.4;
      background: #0f172a;
      padding: 12px;
      border-radius: 6px;
      border-left: 3px solid #38bdf8;
    }}
    .summary-list {{
      list-style-type: none;
    }}
    .summary-list li {{
      font-size: 13px;
      line-height: 1.5;
      margin-bottom: 8px;
      padding-left: 14px;
      position: relative;
      color: #cbd5e1;
    }}
    .summary-list li::before {{
      content: "-";
      position: absolute;
      left: 0;
      color: #38bdf8;
      font-weight: bold;
    }}
    .legend-card {{
      display: flex;
      flex-direction: column;
      gap: 8px;
      font-size: 12px;
    }}
    .legend-item {{
      display: flex;
      align-items: center;
      gap: 8px;
    }}
    .legend-color {{
      width: 14px;
      height: 14px;
      border-radius: 3px;
    }}
    .detail-container {{
      padding: 18px;
      flex: 1;
    }}
    .node-detail-box {{
      background: #0f172a;
      padding: 14px;
      border-radius: 6px;
      border: 1px solid #334155;
      font-size: 13px;
      line-height: 1.5;
    }}
    .node-detail-box h3 {{
      font-size: 14px;
      color: #f8fafc;
      margin-bottom: 6px;
    }}
    .node-detail-meta {{
      font-size: 11px;
      color: #94a3b8;
      margin-bottom: 10px;
      word-break: break-all;
    }}
    .node-detail-content {{
      color: #e2e8f0;
      max-height: 250px;
      overflow-y: auto;
      padding-right: 4px;
    }}
    /* Panel ben phai: Do thi tuong tac */
    .graph-panel {{
      flex: 1;
      background-color: #0b1120;
      position: relative;
    }}
    #network {{
      width: 100%;
      height: 100%;
    }}
    .instruction-tooltip {{
      position: absolute;
      top: 12px;
      right: 12px;
      background: rgba(30, 41, 59, 0.85);
      border: 1px solid #334155;
      padding: 6px 12px;
      border-radius: 4px;
      font-size: 12px;
      color: #94a3b8;
      pointer-events: none;
    }}
  </style>
</head>
<body>

  <header>
    <h1>TRUC QUAN HOA DO THI SUY LUAN - FIA F1 REGULATIONS</h1>
    <div class="stats-bar">
      <div class="stat-pill">Thoi gian: <strong>{stats.get('execution_time_seconds', 0)}s</strong></div>
      <div class="stat-pill">Seeds: <strong>{stats.get('num_seeds', 0)}</strong></div>
      <div class="stat-pill">Ngoai le: <strong>{stats.get('num_exceptions', 0)}</strong></div>
      <div class="stat-pill">Nut hien thi: <strong>{len(vis_nodes)}</strong></div>
    </div>
  </header>

  <div class="container">
    <!-- Panel Trai: Noi dung phap ly -->
    <div class="left-panel">
      <div class="section-card">
        <div class="section-title">Cau hoi tra cuu</div>
        <div class="query-box">"{query}"</div>
      </div>

      <div class="section-card">
        <div class="section-title">Ket luan suy luan phap ly</div>
        <ul class="summary-list">
          {summary_html}
        </ul>
      </div>

      <div class="section-card">
        <div class="section-title">Chu giai loai nut & quan he</div>
        <div class="legend-card">
          <div class="legend-item">
            <span class="legend-color" style="background:#e53e3e;"></span>
            <span>[NGOAI LE] Dieu khoan loai tru / bat chap (Exception)</span>
          </div>
          <div class="legend-item">
            <span class="legend-color" style="background:#3182ce;"></span>
            <span>[SEED] Dieu khoan goc tim thay boi Vector Search</span>
          </div>
          <div class="legend-item">
            <span class="legend-color" style="background:#38a169;"></span>
            <span>[LIEN KET] Dieu khoan mo rong theo quan he logic</span>
          </div>
          <div class="legend-item" style="margin-top:4px;">
            <span style="color:#e53e3e; font-weight:bold;">---►</span>
            <span>Mui ten do dut doan: Quan he NGOAI_LE / BAT_CHAP</span>
          </div>
          <div class="legend-item">
            <span style="color:#805ad5; font-weight:bold;">──►</span>
            <span>Mui ten tim: Quan he PHU_THUOC / TUAN_THU</span>
          </div>
        </div>
      </div>

      <div class="detail-container">
        <div class="section-title">Chi tiet dieu khoan duoc chon</div>
        <div id="node-detail-panel" class="node-detail-box">
          <p style="color:#94a3b8; font-style:italic;">Click vao bat ky nut nao tren do thi ben phai de xem toan van dieu luat va vi tri phan cap.</p>
        </div>
      </div>
    </div>

    <!-- Panel Phai: Do thi Vis.js -->
    <div class="graph-panel">
      <div class="instruction-tooltip">Dung chuot de cuon zoom, keo de xoay do thi, click nut de xem noi dung</div>
      <div id="network"></div>
    </div>
  </div>

  <script type="text/javascript">
    const nodes = new vis.DataSet({json.dumps(vis_nodes, ensure_ascii=False)});
    const edges = new vis.DataSet({json.dumps(vis_edges, ensure_ascii=False)});

    const container = document.getElementById('network');
    const data = {{ nodes: nodes, edges: edges }};
    const options = {{
      physics: {{
        barnesHut: {{
          gravitationalConstant: -3500,
          centralGravity: 0.3,
          springLength: 160,
          springConstant: 0.04,
          damping: 0.09
        }},
        stabilization: {{ iterations: 150 }}
      }},
      interaction: {{
        hover: true,
        tooltipDelay: 100,
        zoomView: true,
        dragView: true
      }},
      nodes: {{
        borderWidth: 2,
        shadow: true
      }},
      edges: {{
        smooth: {{ type: 'cubicBezier', forceDirection: 'none' }},
        shadow: true
      }}
    }};

    const network = new vis.Network(container, data, options);

    // Xu ly su kien click nut de xem chi tiet
    network.on("click", function (params) {{
      if (params.nodes.length > 0) {{
        const nodeId = params.nodes[0];
        const clickedNode = nodes.get(nodeId);
        if (clickedNode && clickedNode.custom_data) {{
          const d = clickedNode.custom_data;
          const panel = document.getElementById("node-detail-panel");
          panel.innerHTML = `
            <h3>${{d.ma}} <span style="font-size:11px; color:#38bdf8;">${{d.tag}}</span></h3>
            <div class="node-detail-meta">
              <strong>Phan cap:</strong> ${{d.breadcrumb || 'N/A'}}<br>
              <strong>Loai:</strong> ${{d.loai}} | <strong>Diem he thong:</strong> ${{d.score}}
              ${{d.tieu_de ? `<br><strong>Tieu de:</strong> ${{d.tieu_de}}` : ''}}
            </div>
            <div class="node-detail-content">
              <strong>Noi dung quy dinh:</strong><br>
              ${{d.text || '(Khong co noi dung chi tiet)'}}
            </div>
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


def visualize(query: str, top_k_seed: int = 5, context_budget: int = 8, open_browser: bool = True):
    """
    Truy xuat va mo file HTML truc quan hoa.
    """
    print("=" * 75)
    print("  TRUC QUAN HOA DO THI SUY LUAN (VISUALIZE REASONING)")
    print(f"  Cau hoi: \"{query}\"")
    print("=" * 75)

    retriever = GraphRetriever()
    try:
        print("\n[1/3] Dang truy xuat Vector Seeds va Neo4j Multi-hop Subgraph...")
        retrieval_res = retriever.retrieve(query, top_k_seed=top_k_seed, context_budget=context_budget)

        print("[2/3] Dang tong hop chuoi suy luan va sinh file HTML...")
        html_file = generate_reasoning_html(retrieval_res)
        abs_path = os.path.abspath(html_file)
        print(f"  -> File HTML da duoc tao: {abs_path}")

        if open_browser:
            print("[3/3] Dang mo trinh duyet truc quan hoa...")
            webbrowser.open(f"file:///{abs_path}")
            print("  -> Hoan tat! Ban co the xem do thi va click vao tung nut tren trinh duyet.")

        return abs_path
    finally:
        retriever.close()


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "Thay lop trong dieu kien troi mua?"
    visualize(q)
