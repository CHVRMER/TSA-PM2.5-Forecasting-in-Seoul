# h=0·h=12 분리 히트맵

- [h=0 SVG](heatmap_h0_Helvetica.svg)
- [h=12 SVG](heatmap_h12_Helvetica.svg)
- [h=0 PNG](heatmap_h0_Helvetica.png)
- [h=12 PNG](heatmap_h12_Helvetica.png)

수치·지역·계절 순서는 기존 Common64 로컬 R1 그림과 같습니다. 연간 개선율 카드와 사례 강조 테두리를 제거하고 히트맵 두 개를 각각 저장했습니다.

두 그림은 동일한 −25~+25% 범위이며, 음수 끝은 RGB(205,59,59) `#CD3B3B`, 0은 흰색, 양수 끝은 RGB(68,114,194) `#4472C2`입니다. 작은 별표는 수도권 가을15/16곳·호남 여름11/12곳의 점 추정임을 나타냅니다.

현재 설치된 실제 **Helvetica.ttf**를 사용해 PNG와 SVG를 다시 생성했습니다. SVG는 글자 윤곽을 포함하므로 다른 컴퓨터의 글꼴 설치 여부에 영향을 받지 않습니다. 이전에 Helvetica가 없어 벡터 지정만 제공했던 상태를 완료했습니다.

재생성은 `make_heatmaps.py --font-path "C:/path/Helvetica.ttf"`로 실행합니다. PNG는 300dpi이며 `.preview/`는 배치 검사용입니다.

원 자료는 수정하지 않았습니다. 수치·폰트 상태·색상 검증은 [audit.json](audit.json)에 기록했습니다.
