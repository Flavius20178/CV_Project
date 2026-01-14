import cv2
import numpy as np
from matplotlib import pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Rectangle

class Visualizer:
    """Enhanced visualization for potato/stone classification results."""
    
    def __init__(self):
        pass

    def draw_results_on_image(self, img_bgr, results):
        """Draw bounding boxes and labels on image with color coding.
        
        Args:
            img_bgr: Input image in BGR format
            results: List of classification results with labels and bounding boxes
            
        Returns:
            Image with drawn results (potatoes in green, stones in red)
        """
        out = img_bgr.copy()
        for r in results:
            x, y, w, h = r["bbox"]
            label = r["label"]
            conf = r["conf"]
            
            # Color: Green for potato, Red for stone
            color = (0, 255, 0) if label == "POTATO" else (0, 0, 255)
            
            # Draw bounding box
            cv2.rectangle(out, (x, y), (x+w, y+h), color, 2)
            
            # Draw label and confidence
            text = f'{label} {conf:.2f}'
            cv2.putText(out, text, (x, max(20, y-8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
        
        return out

    def create_mask_visualization(self, img_bgr, obj_masks, results):
        """Create visualization showing individual object masks colored by classification.
        
        Args:
            img_bgr: Original image
            obj_masks: List of object masks
            results: List of classification results
            
        Returns:
            Image with colored masks overlaid
        """
        mask_viz = img_bgr.copy()
        
        for mask, result in zip(obj_masks, results):
            label = result["label"]
            
            # Create colored mask overlay
            if label == "POTATO":
                color = (0, 255, 0)  # Green
                alpha = 0.3
            else:
                color = (0, 0, 255)  # Red
                alpha = 0.3
            
            # Apply color to masked region
            mask_region = mask > 0
            for c in range(3):
                mask_viz[:, :, c][mask_region] = (
                    alpha * color[c] + (1 - alpha) * mask_viz[:, :, c][mask_region]
                ).astype(np.uint8)
        
        return mask_viz

    def create_composite_visualization(self, img_bgr, fg_mask, obj_masks, results, summary_text):
        """Create a 2x2 composite visualization showing:
        - Original image with bounding boxes
        - Foreground mask
        - Individual object masks
        - Summary statistics
        
        Args:
            img_bgr: Original image
            fg_mask: Foreground mask
            obj_masks: List of object masks
            results: List of classification results
            summary_text: Summary statistics text
            
        Returns:
            Composite image
        """
        h, w = img_bgr.shape[:2]
        
        # Create 2x2 grid
        grid_h, grid_w = h, w
        composite = np.ones((grid_h * 2, grid_w * 2, 3), dtype=np.uint8) * 255
        
        # Top-left: Original with bounding boxes
        annotated = self.draw_results_on_image(img_bgr, results)
        composite[:grid_h, :grid_w] = annotated
        
        # Top-right: Foreground mask (convert to BGR)
        fg_viz = cv2.cvtColor(fg_mask, cv2.COLOR_GRAY2BGR)
        composite[:grid_h, grid_w:] = fg_viz
        
        # Bottom-left: Mask visualization
        mask_viz = self.create_mask_visualization(img_bgr, obj_masks, results)
        composite[grid_h:, :grid_w] = mask_viz
        
        # Bottom-right: Summary text
        summary_viz = np.ones((grid_h, grid_w, 3), dtype=np.uint8) * 255
        y_offset = 30
        for line in summary_text.split('\n'):
            cv2.putText(summary_viz, line, (20, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
            y_offset += 40
        composite[grid_h:, grid_w:] = summary_viz
        
        return composite

    def create_matplotlib_report(self, img_bgr, results, potatoes, stones, pct_stones, save_path=None):
        """Create a detailed matplotlib report with statistics and visualizations.
        
        Args:
            img_bgr: Original image
            results: List of classification results
            potatoes: Count of potatoes
            stones: Count of stones
            pct_stones: Percentage of stones
            save_path: Optional path to save the figure
        """
        fig = plt.figure(figsize=(14, 10))
        
        # Convert BGR to RGB for matplotlib
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
        # Plot 1: Original image with bounding boxes
        ax1 = plt.subplot(2, 3, 1)
        annotated_rgb = cv2.cvtColor(self.draw_results_on_image(img_bgr, results), cv2.COLOR_BGR2RGB)
        ax1.imshow(annotated_rgb)
        ax1.set_title("Annotated Image", fontsize=12, fontweight='bold')
        ax1.axis('off')
        
        # Plot 2: Confidence distribution
        ax2 = plt.subplot(2, 3, 2)
        confs = [r["conf"] for r in results]
        colors = ['green' if r["label"] == "POTATO" else 'red' for r in results]
        ax2.bar(range(len(confs)), confs, color=colors, alpha=0.7)
        ax2.set_title("Confidence Scores", fontsize=12, fontweight='bold')
        ax2.set_ylabel("Confidence")
        ax2.set_xlabel("Object Index")
        ax2.set_ylim([0, 1])
        
        # Plot 3: Classification summary pie chart
        ax3 = plt.subplot(2, 3, 3)
        if potatoes > 0 or stones > 0:
            labels = [f'Potatoes ({potatoes})', f'Stones ({stones})']
            sizes = [potatoes, stones]
            colors_pie = ['green', 'red']
            ax3.pie(sizes, labels=labels, colors=colors_pie, autopct='%1.1f%%', startangle=90)
            ax3.set_title("Classification Distribution", fontsize=12, fontweight='bold')
        else:
            ax3.text(0.5, 0.5, 'No objects detected', ha='center', va='center')
            ax3.set_title("Classification Distribution", fontsize=12, fontweight='bold')
        
        # Plot 4: Image with original scale
        ax4 = plt.subplot(2, 3, 4)
        ax4.imshow(img_rgb)
        ax4.set_title("Original Image", fontsize=12, fontweight='bold')
        ax4.axis('off')
        
        # Plot 5: Summary statistics table
        ax5 = plt.subplot(2, 3, 5)
        ax5.axis('off')
        summary_data = [
            ['Metric', 'Value'],
            ['Total Objects', str(len(results))],
            ['Potatoes', str(potatoes)],
            ['Stones', str(stones)],
            ['% Stones', f'{pct_stones:.1f}%'],
            ['Avg Confidence', f'{np.mean(confs):.3f}' if confs else 'N/A'],
        ]
        table = ax5.table(cellText=summary_data, cellLoc='center', loc='center',
                         colWidths=[0.5, 0.5])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        # Header styling
        for i in range(2):
            table[(0, i)].set_facecolor('#40466e')
            table[(0, i)].set_text_props(weight='bold', color='white')
        ax5.set_title("Summary Statistics", fontsize=12, fontweight='bold')
        
        # Plot 6: Feature distribution (if available)
        ax6 = plt.subplot(2, 3, 6)
        potato_scores = [r["dbg"][3] if len(r["dbg"]) > 3 else 0 for r in results if r["label"] == "POTATO"]
        stone_scores = [r["dbg"][3] if len(r["dbg"]) > 3 else 0 for r in results if r["label"] == "STONE"]
        
        if potato_scores or stone_scores:
            ax6.hist([potato_scores, stone_scores], label=['Potatoes', 'Stones'], 
                    color=['green', 'red'], alpha=0.7, bins=5)
            ax6.set_title("Circularity Distribution", fontsize=12, fontweight='bold')
            ax6.set_xlabel("Circularity")
            ax6.set_ylabel("Frequency")
            ax6.legend()
        else:
            ax6.text(0.5, 0.5, 'No feature data', ha='center', va='center')
            ax6.set_title("Circularity Distribution", fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Report saved to {save_path}")
        
        return fig

    def display_results(self, img_bgr, fg_mask, obj_masks, results, summary_text, 
                       potatoes, stones, pct_stones):
        """Display all visualizations in a single window or multiple windows.
        
        Args:
            img_bgr: Original image
            fg_mask: Foreground mask
            obj_masks: List of object masks
            results: List of classification results
            summary_text: Summary statistics text
            potatoes: Count of potatoes
            stones: Count of stones
            pct_stones: Percentage of stones
        """
        # Display composite visualization
        composite = self.create_composite_visualization(img_bgr, fg_mask, obj_masks, 
                                                        results, summary_text)
        cv2.imshow("Classification Results - Composite View", composite)
        
        # Also display the annotated original
        annotated = self.draw_results_on_image(img_bgr, results)
        cv2.imshow("Annotated Image", annotated)
        
        print(summary_text)
        print("\nVisualization windows opened. Press any key to close.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def display_matplotlib_report(self, img_bgr, results, potatoes, stones, pct_stones):
        """Display matplotlib-based report.
        
        Args:
            img_bgr: Original image
            results: List of classification results
            potatoes: Count of potatoes
            stones: Count of stones
            pct_stones: Percentage of stones
        """
        self.create_matplotlib_report(img_bgr, results, potatoes, stones, pct_stones)
        plt.show()